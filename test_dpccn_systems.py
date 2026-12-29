"""
Test-only: one system's speaker embeddings through a frozen, silence-trimmed DPCCN extractor, scored the
same way as eval_ovl_testset_vs_pyannote.py --tse_assign mixed, so the two scripts give the same numbers.

  clean            teacher on each clean source, edge silence trimmed (trim_edges, as in training);
                   true order: embedding k is scored against source k
  student          dual-embedding student on the mixture; unordered -> waveform PIT
  student_causal   (ECAPA space) causal student; unordered -> waveform PIT
  label_map        label-trained dual-embedding model + linear map into the teacher space; waveform PIT

Waveform PIT: both embeddings are extracted and the two estimates go to the two sources by the
permutation with the higher total SI-SDR (trainer.test's rule). All embeddings are L2-normalised; the
DPCCN is scale-invariant in its conditioning (SI-SDR unchanged for scales 0.5-4), so this changes nothing
but keeps every system on the same footing.

Data: the train_dpcnn.py test split through LibriMixDataModule with batch_size=1 (no zero padding).
The wesep loader seeds each mixture's noise with its mixture ID, so this is the same audio as the eval
script. Prints per-utterance SI-SDR / SI-SDRi (mean, median, share below -5 dB, share improved) for all
mixtures, no noise, noise added and SNR <= 0 dB; for PIT systems also the swap rate, the
duplicate-assignment rate and SI-SDRi on distinct vs duplicate mixtures. Optional PESQ / STOI / DNSMOS.

Usage (3 GPUs, DDP):
  SPACE=wavlm SYSTEM=clean          python test_dpccn_systems.py
  SPACE=wavlm SYSTEM=student        python test_dpccn_systems.py
  SPACE=wavlm SYSTEM=label_map      python test_dpccn_systems.py
  SPACE=ecapa SYSTEM=clean          python test_dpccn_systems.py
  SPACE=ecapa SYSTEM=student        python test_dpccn_systems.py
  SPACE=ecapa SYSTEM=student_causal python test_dpccn_systems.py
  QUALITY=0 skips PESQ / STOI / DNSMOS (much faster).
"""
import datetime
import importlib
import os
import sys
import time
import warnings

import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from omegaconf import OmegaConf
from pathlib import Path
from torchmetrics.functional.audio import scale_invariant_signal_distortion_ratio as si_sdr

sys.path.append("/home/sidcs/")  # must precede the imports below: models/* import `wesep.*`
from dataset.dataloader import LibriMixDataModule
from models.dpcnn import DPCCN
from metrics import SE_metrics

warnings.filterwarnings("ignore")

CKPTS = "/tmp/sidcs/turbo/sidcs_backup/model_ckpts"
CONFIG = {
    "wavlm": {
        "teacher": ("wavlm_single_embedding.model:SpeakerEncoderWrapper", {"emb_dim": 256},
                    f"{CKPTS}/librispeech_asp_wavlm_tr360/best-epoch=62-val_separation=0.000.ckpt"),
        "extractor": f"{CKPTS}/pDCCRN_2sp_teacher_emb_wavlm_silence_trim/last.ckpt",
        "systems": {
            "student": ("wavlm_dual_embedding.model:SpeakerEncoderDualWrapper", {"emb_dim": 256},
                        f"{CKPTS}/librispeech_asp_ft_wavlm_linear_dualemb_tr360/best-epoch=49-val_separation=0.000.ckpt"),
            "label_map": ("wavlm_dual_embedding.model:SpeakerEncoderDualWrapper", {"emb_dim": 256, "finetune_wavlm": True},
                          "/home/sidcs.csegpu1/model_ckpts/ft_wavlm_linear_dualemb_noteacher_tr360/best-epoch=12-val_separation=0.000.ckpt"),
        },
        # fitted to silence-trimmed teacher targets, to match this extractor
        "linear_map": f"{CKPTS}/ft_wavlm_linear_dualemb_noteacher_tr360_linearmappingtotr/best-epoch=47-val_separation=0.000.ckpt",
    },
    "ecapa": {
        "teacher": ("wavlm_single_embedding.model:ECAPA_TDNN", {"C": 1024},
                    f"{CKPTS}/ecapa_tdnn_arcface_tr360/best-epoch=30-val_separation=0.000.ckpt"),
        "extractor": f"{CKPTS}/pDCCRN_2sp_teacher_emb_ECAPA_silence_trim/last.ckpt",
        "systems": {
            # Use the same model class and arguments as the runs behind panel 6 (9.10 / 8.15 dB). If the ECAPA
            # students were built with another class, change the "module:Class" string; strict loading fails
            # loudly on a mismatch.
            "student": ("wavlm_dual_embedding.model:SpeakerEncoderDualWrapper", {"emb_dim": 256},
                        f"{CKPTS}/ECAPA_UNMIX_2048_teacher_ECAPA/best-epoch=74-val_separation=0.000.ckpt"),
            "student_causal": ("wavlm_dual_embedding.model:SpeakerEncoderDualWrapper", {"emb_dim": 256},
                               f"{CKPTS}/CAUSAL_ECAPA_UNMIX_2048_teacher_ECAPA_redo/best-epoch=48-loss=0.1658.ckpt"),
        },
    },
}
DATA_ROOT = "/tmp/sidcs/turbo/sidcs_backup/datasets/LibriMix/LibriMix"
SPEAKER_MAP = f"{DATA_ROOT}/Libriuni_05_08/Libri2Mix_ovl50to80/wav16k/min/metadata/train360_mapping.json"
TSE_CONFIG = Path("/home/sidcs/wesep/confs/config_dpcnn.yaml")
ETA_PRINT_INTERVAL = 30  # seconds


def build(spec):
    """'module:Class' -> class."""
    mod, cls = spec.split(":")
    return getattr(importlib.import_module(mod), cls)


def trim_edges(x, thr=1e-4, pad=160):
    """train_dpcnn.py's trim_edges: cut the zero padding before the first and after the last sample above
    `thr`, keeping 10 ms on each side. x: [T]."""
    idx = torch.nonzero(x.abs() > thr).squeeze(-1)
    if idx.numel() == 0:
        return x
    return x[max(int(idx[0]) - pad, 0): min(int(idx[-1]) + 1 + pad, x.shape[-1])]


def strip_dual_model_weights(state):
    out = {}
    for k, v in state.items():
        if not k.startswith("model."):
            continue
        k2 = k[len("model."):]
        if k2.startswith(("single_sp_model.", "arcface_loss.")):
            continue
        out[k2] = v
    return out


class SystemTest(pl.LightningModule):
    def __init__(self, space, system, quality=True):
        super().__init__()
        cfg = CONFIG[space]
        assert system == "clean" or system in cfg["systems"], f"{system!r} is not defined for space {space!r}"
        self.space, self.system, self.quality = space, system, quality
        self.pit = system != "clean"
        self.assign_rule = "waveform PIT" if self.pit else "true order"

        # teacher (frozen)
        spec, kw, path = cfg["teacher"]
        self.teacher = build(spec)(**kw)
        state = torch.load(path, map_location="cpu")["state_dict"]
        self.teacher.load_state_dict({k[len("model."):]: v for k, v in state.items()
                                      if k.startswith("model.") and "arcface" not in k}, strict=True)

        # extractor (frozen), loaded here so nothing else in its checkpoint can overwrite the other models
        with TSE_CONFIG.open() as f:
            hp = OmegaConf.merge(*[OmegaConf.create(d) for d in yaml.safe_load_all(f)])
        self.model = DPCCN(**hp.model_args.tse_model)
        state = torch.load(cfg["extractor"], map_location="cpu")["state_dict"]
        self.model.load_state_dict({k[len("model."):]: v for k, v in state.items() if k.startswith("model.")}, strict=True)
        stored = {k[len("single_sp_model."):]: v for k, v in state.items() if k.startswith("single_sp_model.")}
        own = self.teacher.state_dict()
        same = bool(stored) and stored.keys() == own.keys() and all(torch.equal(stored[k], own[k].cpu()) for k in own)
        print(f"[tse] {cfg['extractor']}: trained with this teacher = {same}")

        # system under test
        self.encoder, self.linear_map = None, None
        if system != "clean":
            spec, kw, path = cfg["systems"][system]
            self.encoder = build(spec)(**kw)
            self.encoder.load_state_dict(strip_dual_model_weights(torch.load(path, map_location="cpu")["state_dict"]), strict=True)
            print(f"[system] {system}: {path}")
        if system == "label_map":
            self.linear_map = nn.Linear(256, 256)
            state = torch.load(cfg["linear_map"], map_location="cpu")["state_dict"]
            self.linear_map.load_state_dict({k[len("linear_map."):]: v for k, v in state.items() if k.startswith("linear_map.")},
                                            strict=True)
            print(f"[system] linear map: {cfg['linear_map']}")
        for m in (self.teacher, self.model, self.encoder, self.linear_map):
            if m is not None:
                m.eval().requires_grad_(False)

    # ------------------------------------------------------------------
    @torch.no_grad()
    def embeddings(self, mix, source):
        """-> [2, D] unit embeddings of one mixture (batch_size=1)."""
        if self.system == "clean":
            e = torch.stack([self.teacher(trim_edges(source[0, k])[None])[0] for k in range(2)])
        else:
            e = self.encoder(mix)[0]                                   # [2, D]
            if self.linear_map is not None:
                e = self.linear_map(e)
        return F.normalize(e.float(), dim=-1)

    def on_test_start(self):
        self.rows = []  # per mixture: [snr, sisdr_s1, sisdr_s2, sisdri_s1, sisdri_s2, swapped, duplicate]
        self.se = SE_metrics(device="cpu") if self.quality else None
        self._t0 = self._last = time.time()

    @torch.no_grad()
    def test_step(self, batch, batch_idx):
        mix, source, _ = batch                                         # [1, T], [1, 2, T]
        assert mix.shape[0] == 1, "run with batch_size=1 (no padding)"
        mix = mix.reshape(1, -1)
        L = min(mix.shape[-1], source.shape[-1])
        mix, source = mix[..., :L], source[..., :L]
        e = self.embeddings(mix, source)
        out, _ = self.model(mix.expand(2, -1).contiguous(), e)          # [2, T'], one estimate per embedding
        L = min(L, out.shape[-1])
        est, ref, m = out[:, :L].float(), source[0, :, :L].float(), mix[0, :L].float()

        S = si_sdr(est[:, None, :].expand(2, 2, L), ref[None].expand(2, 2, L))   # S[j, k]: estimate j vs source k
        swapped = bool(self.pit and (S[0, 1] + S[1, 0] > S[0, 0] + S[1, 1]))
        perm = [1, 0] if swapped else [0, 1]                              # estimate scored against source k
        sd = torch.stack([S[perm[k], k] for k in range(2)])
        sd_mix = si_sdr(m[None].expand(2, L), ref)
        duplicate = bool((S[0, 1] > S[0, 0]) == (S[1, 1] > S[1, 0]))     # both estimates prefer the same source
        noise = mix[0, :L] - source[0, :, :L].sum(0)
        snr = float("inf") if noise.abs().max() <= 1e-4 else \
            float(10 * torch.log10(source[0, :, :L].sum(0).pow(2).mean() / noise.pow(2).mean()))
        self.rows.append([snr, *sd.tolist(), *(sd - sd_mix).tolist(), float(swapped), float(duplicate)])
        if self.se is not None:
            for k in range(2):
                self.se.update(est[perm[k]][None].cpu(), ref[k][None].cpu())

    def on_test_batch_end(self, outputs, batch, batch_idx, dataloader_idx=0):
        if not self.trainer.is_global_zero:
            return
        total, done, now = self.trainer.num_test_batches[dataloader_idx], batch_idx + 1, time.time()
        if done != total and now - self._last < ETA_PRINT_INTERVAL:
            return
        self._last, el = now, now - self._t0
        print(f"[test] {done}/{total} | elapsed {datetime.timedelta(seconds=int(el))} | "
              f"ETA {datetime.timedelta(seconds=int(el / done * (total - done)))}", file=sys.stderr, flush=True)

    def on_test_epoch_end(self):
        r = torch.tensor(self.rows, dtype=torch.float64, device=self.device)
        r = self.all_gather(r).reshape(-1, r.shape[-1]).cpu().numpy()   # equal shards: 3,000 / 3 GPUs
        if self.se is not None:
            for k, v in self.se.compute().items():
                self.log(f"test/{k}", v, sync_dist=True)
        if not self.trainer.is_global_zero:
            return
        snr, sd, sdi, swap, dup = r[:, 0], r[:, 1:3], r[:, 3:5], r[:, 5], r[:, 6]
        print(f"\n=== {self.space} / {self.system} | {len(r)} mixtures, both speakers | "
              f"{self.assign_rule} ===")
        subsets = [("all", np.ones(len(r), bool)), ("no noise", ~np.isfinite(snr)),
                   ("noise added", np.isfinite(snr)), ("SNR <= 0 dB", np.isfinite(snr) & (snr <= 0))]
        print(f"{'subset':<12} {'n_mix':>6} {'sisdr':>8} {'sisdri':>8} {'median':>8} {'<-5dB':>7} {'improved':>9} {'mix_in':>8}")
        for name, sel in subsets:
            if sel.sum() == 0:
                continue
            a, b = sd[sel].reshape(-1), sdi[sel].reshape(-1)
            print(f"{name:<12} {int(sel.sum()):>6} {a.mean():>8.3f} {b.mean():>8.3f} {np.median(b):>8.3f} "
                  f"{(b < -5).mean():>7.1%} {(b > 0).mean():>9.1%} {(a - b).mean():>8.3f}")
        if self.pit:
            dist = dup == 0
            print(f"swap rate {swap.mean():.1%} | duplicate rate {dup.mean():.1%} | SI-SDRi distinct "
                  f"{sdi[dist].mean():.3f} dB (n={int(dist.sum())}) | duplicate {sdi[~dist].mean():.3f} dB (n={int((~dist).sum())})")


if __name__ == "__main__":
    space = os.environ.get("SPACE", "wavlm")
    system = os.environ.get("SYSTEM", "student")
    quality = os.environ.get("QUALITY", "1") != "0"
    NUM_GPUS, CPUS_PER_TASK = 3, 20

    dm = LibriMixDataModule(data_root=DATA_ROOT, speaker_map_path=SPEAKER_MAP,
                            batch_size=1,                   # no padding: same audio as the eval script
                            num_workers=CPUS_PER_TASK - 1, num_speakers=2)
    module = SystemTest(space, system, quality)
    trainer = pl.Trainer(strategy="ddp", accelerator="gpu", devices=NUM_GPUS, num_nodes=1,
                         logger=False, enable_checkpointing=False, enable_progress_bar=False)
    trainer.test(module, datamodule=dm)   # no ckpt_path: every model is loaded explicitly above