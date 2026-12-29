"""
Frozen TSE extractors conditioned on one 192-d ECAPA_TDNN_GLOB_c512 embedding, behind one interface, so the same
drop-in test (test_ps4_dropin.py) and distillation (train_dualemb_ps4.py) run against each, EXTRACTOR=<name>:

  ps4                 PS4 (huggingface.co/TaurenMountain/PS4): inference.py + checkpoint_epoch037.pt, unmodified.
                      Peak-normalised mixture and enrollment (its load_audio); log-mel front end (n_fft 512, hop 128)
  spk_emb_100         REAL-TSE TSE_BSRNN_SPK, WeSpeaker ECAPA embedding fused by multiplication, Libri2Mix-100,
                      non-causal (Google Drive release with REAL-TSE/wesep-real-tse). Waveform as loaded (its
                      Extractor); Kaldi fbank on x 32768, 25/10 ms, 80 bins, mean CMVN, dither as in config.yaml (1.0)
  spk_emb_causal_100  the same, causal

The three ECAPAs are not the same encoder: REAL-TSE's two share their learnable weights but not all BatchNorm
statistics, and PS4's differs from both in every tensor. Each extractor therefore has its own teacher and student.

  load_encoder(name)    FrozenEncoder: single-speaker [T] (edge-trimmed here) -> [192], the extractor's own
                        enrollment path, used as the distillation teacher
  load_extractor(name)  Extractor:
    .enrolled(mix, w)   the released forward, enrolled on waveform w (edge-trimmed)
    .extract(mix, emb)  the released forward with its encoder's output replaced by emb (forward hook; the
                        enrollment passed in is 1 s of zeros, and an assert checks the hook fired)
    .last               the encoder's own output in the last forward (what the extractor fused)
"""
import importlib
import os
import sys
import types

import torch
import yaml

from ps4_common import CKPTS, SR, STUDENT_DIR, FrozenEncoder, PS4Encoder, load_ps4, peak
from test_dpccn_systems import trim_edges

REALTSE_ROOT = "/z/sidcs/REAL-TSE"
REALTSE_CODE = f"{REALTSE_ROOT}/wesep-real-tse"   # github.com/REAL-TSE/wesep-real-tse @ 2a54097
WESPEAKER_CODE = f"{REALTSE_ROOT}/wespeaker"      # github.com/wenet-e2e/wespeaker @ 8f53b64, the commit REAL-TSE pins
REALTSE_MODELS = f"{REALTSE_ROOT}/pretrained"     # <name>/avg_model.pt + config.yaml
EXTRACTORS = ("ps4", "spk_emb_100", "spk_emb_causal_100")


def student_dir(name):
    """Where train_dualemb_ps4.py keeps the student distilled into this extractor's encoder."""
    return STUDENT_DIR if name == "ps4" else f"{CKPTS}/dualemb_wavlm_teacher_{name}_tr360"


# ---------------------------------------------------------------------------------------------------------
# REAL-TSE
# ---------------------------------------------------------------------------------------------------------
def _import_realtse():
    """wesep-real-tse's model module. Its package is called `wesep` like this repo, whose modules import
    `wesep.*`, so it is imported with this repo's `wesep*` entries set aside and put back afterwards. Both package
    __init__s are skipped (wesep-real-tse's loads its CLI and silero VAD, wespeaker's its CLI): only the model
    code is imported."""
    def ours(k):
        return k in ("wesep", "wespeaker") or k.startswith(("wesep.", "wespeaker."))

    mine = {k: sys.modules.pop(k) for k in list(sys.modules) if ours(k)}
    for name, path in (("wesep", f"{REALTSE_CODE}/wesep"), ("wespeaker", f"{WESPEAKER_CODE}/wespeaker")):
        pkg = types.ModuleType(name)
        pkg.__path__ = [path]
        sys.modules[name] = pkg
    try:
        return importlib.import_module("wesep.models.tse_bsrnn_spk")
    finally:
        for k in [k for k in sys.modules if ours(k)]:
            del sys.modules[k]
        sys.modules.update(mine)


def _no_pretrained(cfg):
    """Their Extractor's disable_pretrained(): every weight comes from avg_model.pt, not from config paths."""
    if not isinstance(cfg, dict):
        return cfg
    return {k: None if k == "pretrained" else _no_pretrained(v) for k, v in cfg.items()}


def _load_realtse(name):
    with open(f"{REALTSE_MODELS}/{name}/config.yaml") as f:
        cfg = _no_pretrained(yaml.safe_load(f))
    assert cfg["model"]["tse_model"] == "TSE_BSRNN_SPK", cfg["model"]
    feats = cfg["model_args"]["tse_model"]["speaker"]["features"]
    assert feats["spkemb"]["enabled"] and not any(feats[f]["enabled"] for f in ("context", "listen", "tfmap", "usef")), \
        f"{name} is conditioned on more than one speaker embedding"
    model = _import_realtse().TSE_BSRNN_SPK(cfg["model_args"]["tse_model"])
    state = torch.load(f"{REALTSE_MODELS}/{name}/avg_model.pt", map_location="cpu", weights_only=True)["models"][0]
    model.load_state_dict(state, strict=True)
    print(f"[{name}] {REALTSE_MODELS}/{name}/avg_model.pt")
    return model.eval().requires_grad_(False)


class RealTSEEncoder(FrozenEncoder):
    """REAL-TSE's enrollment path: its own Kaldi fbank + CMVN + WeSpeaker ECAPA (SpeakerEmbFeature.compute)."""

    def __init__(self, model):
        super().__init__()
        self.spkemb = model.spk_ft.spkemb
        self.requires_grad_(False).eval()

    @torch.no_grad()
    def forward(self, wav):
        """[T] single-speaker audio -> [192] raw embedding."""
        return self.spkemb.compute(trim_edges(wav)[None])[0].float()


# ---------------------------------------------------------------------------------------------------------
# common interface
# ---------------------------------------------------------------------------------------------------------
def _build(name):
    """-> (model, its FrozenEncoder, the module whose output it fuses, its input normalisation)."""
    assert name in EXTRACTORS, f"EXTRACTOR must be one of {EXTRACTORS}, not {name!r}"
    if name == "ps4":
        model = load_ps4()
        return model, PS4Encoder(model), model.spk_model, peak
    model = _load_realtse(name)
    return model, RealTSEEncoder(model), model.spk_ft.spkemb.encoder, lambda x: x


def load_encoder(name):
    return _build(name)[1]


class Extractor:
    def __init__(self, name, device="cpu"):
        self.name = name
        self.model, self.encoder, hooked, self.prep = _build(name)
        self.model.to(device)
        self.emb, self.last, self.calls = None, None, 0
        hooked.register_forward_hook(self._hook)

    def _hook(self, module, inputs, out):
        own = out if torch.is_tensor(out) else out[-1]
        self.last = own
        if self.emb is None:
            return None
        assert self.emb.shape == own.shape, f"{tuple(self.emb.shape)} vs {tuple(own.shape)}"
        self.calls += 1
        emb = self.emb.to(own.dtype)
        return emb if torch.is_tensor(out) else (*out[:-1], emb)

    def _run(self, mix, enroll):
        out = self.model(mix, enroll)
        out = out[0] if isinstance(out, (tuple, list)) else out    # PS4: (s, speaker logits)
        return (out[:, 0] if out.dim() == 3 else out).float()       # REAL-TSE: [B, nspk=1, T]

    @torch.no_grad()
    def enrolled(self, mix, enroll):
        """mix [1, T], enroll [T_e] -> [1, T']: the released forward."""
        return self._run(self.prep(mix), self.prep(trim_edges(enroll))[None])

    @torch.no_grad()
    def extract(self, mix, emb):
        """mix [1, T], emb [B, 192] -> [B, T']: the released forward with its encoder's output swapped for emb."""
        B, calls = emb.shape[0], self.calls
        self.emb = emb
        try:
            out = self._run(self.prep(mix).expand(B, -1).contiguous(), torch.zeros(B, SR, device=mix.device))
        finally:
            self.emb = None
        assert self.calls == calls + 1, "the embedding was not injected"
        return out


def load_extractor(name, device="cpu"):
    return Extractor(name, device)
