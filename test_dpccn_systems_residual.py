"""
Test-only: the residual re-embedding fix for duplicate assignments (panel 7 / Method A), measured against the
one-shot system in the same run, so every number below shares one set of mixtures, one extractor and one rule.

Per mixture (batch_size=1):
  one-shot   the system embeds the mixture -> heads e1, e2; both are extracted; the two estimates go to the two
             sources by waveform PIT (as test_dpccn_systems.py). duplicate = both estimates prefer the same source.
  residual   out1 = DPCCN(mix, e1); residual = mix - alpha * out1, alpha = least-squares gain of out1 in the
             mixture (the extractor is trained with SI-SDR, so out1's level is arbitrary and must be fitted
             before subtracting); a new second embedding from the residual, then out2 = DPCCN(mix, e2'):
               student  the system's own encoder on the residual, keeping the head least similar to e1
               teacher  the single-speaker teacher on the residual (edge silence trimmed): the residual is
                        roughly one speaker plus noise, the teacher's kind of input
             (out1, out2) scored with the same waveform PIT.
  residual as estimate   the scaled residual itself is taken as the second estimate (no second embedding)
  gates      the residual result replaces the one-shot result only on gated mixtures:
               all      every mixture
               oracle   only mixtures the one-shot system got wrong (duplicate): the upper bound with perfect
                        detection
               cos>t    the two mixture heads are similar, cos(e1, e2) > t (label-free, embedding side)
               out>d    the two one-shot estimates are similar, SI-SDR(out_a, out_b) > d dB (label-free, output
                        side: a duplicate is two estimates of the same speaker)
             Every gate is computed from the same run.
Diagnostics, split by whether the one-shot system made a duplicate:
  cos(e2', head 2)       how close the residual embedding is to the mixture's own second head
  cos(e2', other spk)    to the clean teacher embedding of the speaker out1 did NOT extract (higher = right)
  cos(e2', same spk)     to the speaker out1 did extract (higher = the duplicate again)
  out2 -> other spk      share of mixtures where out2 extracts the speaker out1 missed

Usage (3 GPUs, DDP; PESQ / DNSMOS are not computed here):
  SPACE=wavlm SYSTEM=student        python test_dpccn_residual.py
  SPACE=wavlm SYSTEM=label_map      python test_dpccn_residual.py
  SPACE=ecapa SYSTEM=student        python test_dpccn_residual.py
  SPACE=ecapa SYSTEM=student_causal python test_dpccn_residual.py
"""
import datetime
import os
import sys
import time

import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn.functional as F
from torchmetrics.functional.audio import scale_invariant_signal_distortion_ratio as si_sdr

from test_dpccn_systems import DATA_ROOT, SPEAKER_MAP, LibriMixDataModule, SystemTest, trim_edges

VARIANTS = ["student", "teacher"]
TAUS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
DBS = [-5.0, 0.0, 5.0, 10.0, 15.0]
# per-mixture row layout
C_SNR, C_MIX, C_OS, C_DUP, C_COS, C_XSIM, C_RES, C_RESDUP = 0, slice(1, 3), slice(3, 5), 5, 6, 7, slice(8, 10), 10
V_FIELDS = ["sd0", "sd1", "dup", "cos_head2", "cos_other", "cos_same", "hit_other"]
V0 = 11  # first column of the first variant


def vcol(v, field):
    return V0 + VARIANTS.index(v) * len(V_FIELDS) + V_FIELDS.index(field)


def si_matrix(est, ref):
    """est [2, L], ref [2, L] -> S [2, 2], S[j, k] = SI-SDR of estimate j against source k."""
    L = est.shape[-1]
    return si_sdr(est[:, None, :].expand(2, 2, L), ref[None].expand(2, 2, L))


def pit(S):
    """Waveform PIT over two estimates -> (SI-SDR per source [2], duplicate flag)."""
    swap = bool(S[0, 1] + S[1, 0] > S[0, 0] + S[1, 1])
    sd = torch.stack([S[1, 0], S[0, 1]]) if swap else torch.stack([S[0, 0], S[1, 1]])
    duplicate = bool((S[0, 1] > S[0, 0]) == (S[1, 1] > S[1, 0]))
    return sd, duplicate


class ResidualTest(SystemTest):
    def __init__(self, space, system):
        assert system != "clean", "the residual test needs a mixture encoder"
        super().__init__(space, system, quality=False)

    @torch.no_grad()
    def encode(self, wav):
        """[1, T] -> [2, D] unit embeddings from the system's encoder (+ linear map)."""
        e = self.encoder(wav)[0]
        if self.linear_map is not None:
            e = self.linear_map(e)
        return F.normalize(e.float(), dim=-1)

    @torch.no_grad()
    def teach(self, wav):
        """[T] -> [D] unit teacher embedding of single-speaker audio, edge silence trimmed."""
        return F.normalize(self.teacher(trim_edges(wav)[None])[0].float(), dim=-1)

    def on_test_start(self):
        self.rows = []
        self._t0 = self._last = time.time()

    @torch.no_grad()
    def test_step(self, batch, batch_idx):
        mix, source, _ = batch                                         # [1, T], [1, 2, T]
        assert mix.shape[0] == 1, "run with batch_size=1 (no padding)"
        mix = mix.reshape(1, -1)
        L = min(mix.shape[-1], source.shape[-1])
        mix, source = mix[..., :L], source[..., :L]

        # one-shot: both mixture heads through the extractor, waveform PIT
        e = self.encode(mix)                                           # [2, D]
        out, _ = self.model(mix.expand(2, -1).contiguous(), e)         # [2, T']
        L = min(L, out.shape[-1])
        out, mix, ref = out[:, :L].float(), mix[:, :L].float(), source[0, :, :L].float()
        S_os = si_matrix(out, ref)
        sd_os, dup_os = pit(S_os)
        sd_mix = si_sdr(mix.expand(2, L), ref)

        # residual after the first head's estimate, with out1 scaled to its level in the mixture
        out1 = out[:1]
        alpha = (mix * out1).sum() / (out1.pow(2).sum() + 1e-8)
        residual = mix - alpha * out1
        r = self.encode(residual)
        e2 = {"student": r[(r @ e[0]).argmin()], "teacher": self.teach(residual[0])}
        out2, _ = self.model(mix.expand(2, -1).contiguous(), torch.stack([e2[v] for v in VARIANTS]))
        out2 = out2[:, :L].float()

        # diagnostics: which source out1 extracted, and the clean teacher embeddings of both sources
        k1 = int(S_os[0].argmax())
        t = torch.stack([self.teach(ref[k]) for k in range(2)])

        noise = mix[0] - ref.sum(0)
        snr = float("inf") if noise.abs().max() <= 1e-4 else \
            float(10 * torch.log10(ref.sum(0).pow(2).mean() / noise.pow(2).mean()))
        x_sim = float(si_sdr(out[0], out[1]))                          # how alike the two one-shot estimates are
        sd_res, dup_res = pit(si_matrix(torch.cat([out1, residual]), ref))   # residual itself as estimate 2
        row = [snr, *sd_mix.tolist(), *sd_os.tolist(), float(dup_os), float(e[0] @ e[1]), x_sim,
               *sd_res.tolist(), float(dup_res)]
        for j, v in enumerate(VARIANTS):
            S = si_matrix(torch.cat([out1, out2[j:j + 1]]), ref)
            sd, dup = pit(S)
            row += [*sd.tolist(), float(dup), float(e2[v] @ e[1]), float(e2[v] @ t[1 - k1]),
                    float(e2[v] @ t[k1]), float(S[1, 1 - k1] > S[1, k1])]
        self.rows.append(row)

    def on_test_batch_end(self, outputs, batch, batch_idx, dataloader_idx=0):
        if not self.trainer.is_global_zero:
            return
        total, done, now = self.trainer.num_test_batches[dataloader_idx], batch_idx + 1, time.time()
        if done != total and now - self._last < 30:
            return
        self._last, el = now, now - self._t0
        print(f"[test] {done}/{total} | elapsed {datetime.timedelta(seconds=int(el))} | "
              f"ETA {datetime.timedelta(seconds=int(el / done * (total - done)))}", file=sys.stderr, flush=True)

    def on_test_epoch_end(self):
        r = torch.tensor(self.rows, dtype=torch.float64, device=self.device)
        r = self.all_gather(r).reshape(-1, r.shape[-1]).cpu().numpy()   # equal shards: 3,000 / 3 GPUs
        if not self.trainer.is_global_zero:
            return
        snr, mix = r[:, C_SNR], r[:, C_MIX]
        os_i = (r[:, C_OS] - mix).mean(1)                              # one-shot SI-SDRi per mixture
        dup_os, cos12 = r[:, C_DUP] > 0.5, r[:, C_COS]
        N = len(r)
        print(f"\n=== {self.space} / {self.system} | {N} mixtures | residual re-embedding vs one-shot ===")
        print(f"one-shot: SI-SDRi {os_i.mean():.3f} dB | duplicate rate {dup_os.mean():.1%} | "
              f"distinct {os_i[~dup_os].mean():.3f} dB | duplicate {os_i[dup_os].mean():.3f} dB")

        xsim = r[:, C_XSIM]
        detectors = [(f"cos>{t:.1f}", cos12 > t) for t in TAUS] + [(f"out>{d:g}", xsim > d) for d in DBS]
        print("\nDetecting duplicates without labels: heads similar (cos) or one-shot estimates similar (out, dB):")
        print(f"{'gate':<10} {'flagged':>8} {'precision':>10} {'recall':>8}")
        for name, f in detectors:
            prec = (f & dup_os).sum() / max(f.sum(), 1)
            print(f"{name:<10} {f.mean():>8.1%} {prec:>10.1%} {(f & dup_os).sum() / max(dup_os.sum(), 1):>8.1%}")

        low = np.isfinite(snr) & (snr <= 0)
        gates = [("all", np.ones(N, bool)), ("oracle", dup_os)] + detectors
        candidates = [(f"residual embedded by the {v}", (r[:, [vcol(v, 'sd0'), vcol(v, 'sd1')]] - mix).mean(1),
                       r[:, vcol(v, "dup")] > 0.5, v) for v in VARIANTS]
        candidates.append(("residual itself as the second estimate", (r[:, C_RES] - mix).mean(1),
                           r[:, C_RESDUP] > 0.5, None))
        for title, v_i, v_dup, v in candidates:
            print(f"\n--- {title} ---")
            print(f"{'gate':<10} {'gated':>7} {'SI-SDRi':>9} {'gain':>7} {'dup rate':>9} "
                  f"{'on dup':>8} {'on distinct':>12} {'SNR<=0':>8}")
            for name, g in gates:
                fin = np.where(g, v_i, os_i)
                dup = np.where(g, v_dup, dup_os)
                print(f"{name:<10} {g.mean():>7.1%} {fin.mean():>9.3f} {fin.mean() - os_i.mean():>+7.3f} {dup.mean():>9.1%} "
                      f"{fin[dup_os].mean():>8.3f} {fin[~dup_os].mean():>12.3f} {fin[low].mean():>8.3f}")
            if v is None:
                continue
            print("diagnostics      one-shot duplicate   one-shot distinct")
            for field, label in [("cos_head2", "cos(e2', head 2)"), ("cos_other", "cos(e2', other spk)"),
                                 ("cos_same", "cos(e2', same spk)"), ("hit_other", "out2 -> other spk")]:
                x = r[:, vcol(v, field)]
                fmt = (lambda a: f"{a:.1%}") if field == "hit_other" else (lambda a: f"{a:.3f}")
                print(f"{label:<20} {fmt(x[dup_os].mean()):>16} {fmt(x[~dup_os].mean()):>19}")


if __name__ == "__main__":
    space = os.environ.get("SPACE", "wavlm")
    system = os.environ.get("SYSTEM", "student")
    NUM_GPUS, CPUS_PER_TASK = 3, 20

    dm = LibriMixDataModule(data_root=DATA_ROOT, speaker_map_path=SPEAKER_MAP,
                            batch_size=1,                   # no padding: same audio as the eval script
                            num_workers=CPUS_PER_TASK - 1, num_speakers=2)
    module = ResidualTest(space, system)
    trainer = pl.Trainer(strategy="ddp", accelerator="gpu", devices=NUM_GPUS, num_nodes=1,
                         logger=False, enable_checkpointing=False, enable_progress_bar=False)
    trainer.test(module, datamodule=dm)   # no ckpt_path: every model is loaded explicitly in SystemTest