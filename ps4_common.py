"""
PS4 (https://huggingface.co/TaurenMountain/PS4) pieces shared by train_dualemb_ps4.py and test_ps4_dropin.py.
PS4's inference.py and checkpoint are used unmodified.

  load_ps4        PS4's own build_model() + its checkpoint, every weight loaded
  PS4Encoder      PS4's enrollment path (pre-emphasis, log-mel, mean norm, ECAPA_TDNN_GLOB_c512), frozen:
                  the teacher. Single-speaker audio is edge-trimmed and peak-normalised (PS4's load_audio).
  DualStudentPS4  the dual-embedding student (WavLM + projector + two ASP heads), with each head's output layer
                  replaced by an un-normalised Linear into PS4's raw 192-d space. PS4 fuses the embedding by
                  multiplication with no spk_transform, so its norm matters as well as its direction.
"""
import importlib.util
import os

import torch
import torch.nn as nn

from test_dpccn_systems import CKPTS, CONFIG, trim_edges, strip_dual_model_weights   # also puts /home/sidcs/ on sys.path
from wavlm_dual_embedding.model import SpeakerEncoderDualWrapper

# ---- PS4: put the downloaded files here --------------------------------------------------------------
PS4_INFERENCE = "/home/sidcs/PS4/inference.py"           # their inference.py, unmodified
PS4_CKPT = "/home/sidcs/PS4/checkpoint_epoch037.pt"       # their checkpoint
# -------------------------------------------------------------------------------------------------------
STUDENT_INIT = CONFIG["wavlm"]["systems"]["student"][2]   # warm start: the WavLM-space student's body
STUDENT_DIR = f"{CKPTS}/dualemb_wavlm_teacher_PS4_tr360"
SR = 16000
PS4_DIM = 192


def peak(x):
    """PS4's load_audio normalisation: peak to 1 along the last axis."""
    return x / x.abs().amax(-1, keepdim=True).clamp(min=1e-8)


def load_ps4(device="cpu"):
    spec = importlib.util.spec_from_file_location("ps4_inference", PS4_INFERENCE)
    ps4_lib = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ps4_lib)
    model = ps4_lib.build_model(torch.device("cpu"))
    try:
        ckpt = torch.load(PS4_CKPT, map_location="cpu", weights_only=True)
    except Exception as err:   # a third-party pickle: only unpickle arbitrary objects if you trust the file
        if os.environ.get("PS4_TRUST_PICKLE") != "1":
            raise RuntimeError(f"{err}\nThe checkpoint holds non-tensor objects; set PS4_TRUST_PICKLE=1 "
                               "to load it with weights_only=False.") from err
        ckpt = torch.load(PS4_CKPT, map_location="cpu", weights_only=False)
    state = ckpt.get("model", ckpt.get("state_dict", ckpt)) if isinstance(ckpt, dict) else ckpt
    missing, unexpected = model.load_state_dict(state, strict=False)
    # the mel filterbank / window / pre-emphasis buffers are fixed by the constructor; every weight must load
    missing = [k for k in missing if not k.startswith(("spk_encoder.", "preEmphasis."))]
    assert not missing, f"PS4 checkpoint is missing {len(missing)} keys, e.g. {missing[:5]}"
    if unexpected:
        print(f"[ps4] ignored {len(unexpected)} unexpected keys, e.g. {unexpected[:5]}")
    print(f"[ps4] {PS4_CKPT}: epoch {ckpt.get('epoch', 'N/A') if isinstance(ckpt, dict) else 'N/A'}")
    return model.eval().requires_grad_(False).to(device)


class FrozenEncoder(nn.Module):
    """An extractor's own enrollment encoder used as the teacher: forward([T] single-speaker audio) -> [192]."""

    def train(self, mode=True):
        return super().train(False)   # frozen: the ECAPA BatchNorm statistics stay the extractor's

    def embed_sources(self, source):
        """[B, S, T] zero-padded sources -> [B, S, 192]; one utterance at a time, so padding never enters
        the mean normalisation."""
        return torch.stack([torch.stack([self(s) for s in item]) for item in source])


class PS4Encoder(FrozenEncoder):
    """PS4's enrollment encoder, frozen: the same steps as PS4's forward on its enrollment input."""

    def __init__(self, ps4):
        super().__init__()
        self.preEmphasis, self.spk_encoder, self.spk_model = ps4.preEmphasis, ps4.spk_encoder, ps4.spk_model
        self.requires_grad_(False).eval()

    @torch.no_grad()
    def forward(self, wav):
        """[T] single-speaker audio -> [192] raw PS4 embedding."""
        x = self.preEmphasis(peak(trim_edges(wav))[None])
        x = (self.spk_encoder(x) + 1e-8).log()
        x = x - x.mean(-1, keepdim=True)
        return self.spk_model(x.permute(0, 2, 1))[-1][0].float()


class DualStudentPS4(nn.Module):
    """Mixture [B, T] -> [B, 2, 192] raw PS4-space embeddings, unordered."""

    def __init__(self, init=None, finetune_wavlm=True):
        super().__init__()
        self.body = SpeakerEncoderDualWrapper(emb_dim=256, finetune_wavlm=finetune_wavlm)
        if init:
            self.body.load_state_dict(strip_dual_model_weights(torch.load(init, map_location="cpu")["state_dict"]),
                                      strict=True)
            print(f"[student] body initialised from {init}")
        feat = 2 * self.body.emb_dim                   # ASP output: mean + std of the 256-d projection
        self.heads = nn.ModuleList([nn.Linear(feat, PS4_DIM) for _ in range(2)])
        for enc in (self.body.encoder1, self.body.encoder2):
            enc.linear = nn.Identity()                 # the old normalised 256-d outputs are replaced by heads

    def forward(self, audio):
        if audio.dim() == 3:
            audio = audio.squeeze(1)
        feats = self.body.wavlm(audio).last_hidden_state                    # [B, T', 768]
        proj = self.body.projector(feats).chunk(2, dim=-1)                  # 2 x [B, T', 256]
        encs = (self.body.encoder1, self.body.encoder2)
        return torch.stack([head(enc.asp(p.transpose(1, 2)).squeeze(-1))
                            for head, enc, p in zip(self.heads, encs, proj)], dim=1)


def load_student(path, device="cpu"):
    """A train_dualemb_ps4.py checkpoint -> DualStudentPS4, frozen."""
    state = torch.load(path, map_location="cpu")["state_dict"]
    student = DualStudentPS4(init=None)
    student.load_state_dict({k[len("student."):]: v for k, v in state.items() if k.startswith("student.")}, strict=True)
    print(f"[student] {path}")
    return student.eval().requires_grad_(False).to(device)
