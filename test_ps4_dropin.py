"""
Drop-in test: a student distilled into an extractor's enrollment space (train_dualemb_ps4.py) conditions that
unmodified, frozen extractor directly, with no map and no enrollment audio. EXTRACTOR=ps4 | spk_emb_100 |
spk_emb_causal_100 (extractors.py).

The extractor's code and weights are never changed: a forward hook on its own speaker encoder swaps that
encoder's output for the given embedding, and the enrollment passed in is 1 s of zeros (an assert checks the
hook fired on every call).

On the test split (batch_size=1, same audio as test_dpccn_systems.py), per mixture:
  ceiling      the extractor as released, enrolled on each clean source (edge-trimmed), true order
  hook check   the embedding the ceiling's own encoder produced, re-injected through the hook, true order:
               must reproduce the ceiling (max |delta SI-SDR| is printed; the first mixture asserts it)
  drop-in      the student on the mixture -> both heads -> extractor, waveform PIT (as test_dpccn_systems.py)
The drop-in is skipped (ceiling + hook check only) with STUDENT_CKPT=none or when no student is found: run the
ceiling first, and look at the pipeline before training a student if the no-noise ceiling is well below ~10 dB.

Usage (1 GPU):
  EXTRACTOR=spk_emb_100 STUDENT_CKPT=none python test_ps4_dropin.py   # ceiling + hook check
  EXTRACTOR=ps4 python test_ps4_dropin.py                              # best-*.ckpt in student_dir(EXTRACTOR)
  STUDENT_CKPT=/path/to/x.ckpt ...                                     # e.g. a spk_emb_100 student on the causal model
  N_TEST limits the test mixtures.
"""
import datetime
import glob
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchmetrics.functional.audio import scale_invariant_signal_distortion_ratio as si_sdr

from extractors import load_extractor, student_dir
from ps4_common import load_student
from test_dpccn_systems import DATA_ROOT, SPEAKER_MAP, LibriMixDataModule
from test_dpccn_systems_residual import si_matrix, pit
from dataset.dataloader import librimix_collate

OUT_DIR = Path(__file__).resolve().parent / "analysis" / "ps4_dropin"
ETA_PRINT_INTERVAL = 30  # seconds
HOOK_TOL_DB = 0.01


class Progress:
    def __init__(self, name, total):
        self.name, self.total = name, total
        self.t0 = self.last = time.time()

    def __call__(self, done):
        now = time.time()
        if done != self.total and now - self.last < ETA_PRINT_INTERVAL:
            return
        self.last, el = now, now - self.t0
        print(f"[{self.name}] {done}/{self.total} | elapsed {datetime.timedelta(seconds=int(el))} | "
              f"ETA {datetime.timedelta(seconds=int(el / done * (self.total - done)))}", file=sys.stderr, flush=True)


# per-mixture row layout (student columns are NaN without a student)
C_SNR, C_MIX, C_CEIL, C_HOOK, C_ST, C_SWAP, C_DUP, C_COS, C_LOGN = \
    0, slice(1, 3), slice(3, 5), slice(5, 7), slice(7, 9), 9, 10, slice(11, 13), slice(13, 15)
N_COLS = 15


@torch.no_grad()
def test(ext, student, dataset, device, num_workers):
    n = int(os.environ.get("N_TEST", "0")) or len(dataset)
    loader = DataLoader(Subset(dataset, range(n)), batch_size=1, num_workers=num_workers,
                        collate_fn=librimix_collate)   # no padding: same audio as test_dpccn_systems.py
    rows, prog = [], Progress("test", n)
    for i, (mix, source, _) in enumerate(loader):
        mix = mix.to(device).reshape(1, -1)
        L = min(mix.shape[-1], source.shape[-1])
        mix, ref = mix[..., :L], source[0, :, :L].to(device).float()

        # ceiling: the extractor as released, enrolled on each clean source; p = what its encoder produced
        ceil, p = [], []
        for k in range(2):
            torch.manual_seed(k)                       # REAL-TSE's fbank dithers: fixed draws, for the check below
            ceil.append(ext.enrolled(mix, ref[k]))
            p.append(ext.last[0].float())
            if i == 0:   # the teacher used for distillation must be the extractor's own enrollment path
                torch.manual_seed(k)
                assert torch.allclose(ext.encoder(ref[k]), p[k], atol=1e-3, rtol=1e-3), "encoder != extractor forward"
        ceil, p = torch.cat(ceil), torch.stack(p)
        # hook check: the ceiling's own embeddings, re-injected
        hook = ext.extract(mix, p)
        outs = [ceil, hook]
        if student is not None:
            e = student(mix)[0].float()                                             # [2, 192], unordered
            outs.append(ext.extract(mix, e))
        L = min(L, *(o.shape[-1] for o in outs))                                    # REAL-TSE's iSTFT may be shorter
        ceil, hook, mix, ref = ceil[:, :L], hook[:, :L], mix[:, :L], ref[:, :L]
        sd_ceil, sd_hook = si_sdr(ceil, ref), si_sdr(hook, ref)
        if i == 0:
            assert (sd_ceil - sd_hook).abs().max() < HOOK_TOL_DB, f"hook check failed: {sd_ceil} vs {sd_hook}"

        row = np.full(N_COLS, np.nan)
        sd_mix = si_sdr(mix.float().expand(2, L), ref)
        noise = mix[0] - ref.sum(0)
        row[C_SNR] = float("inf") if noise.abs().max() <= 1e-4 else \
            float(10 * torch.log10(ref.sum(0).pow(2).mean() / noise.pow(2).mean()))
        row[C_MIX], row[C_CEIL], row[C_HOOK] = sd_mix.tolist(), sd_ceil.tolist(), sd_hook.tolist()
        if student is not None:
            S = si_matrix(outs[2][:, :L], ref)
            sd_st, dup = pit(S)
            swap = bool(S[0, 1] + S[1, 0] > S[0, 0] + S[1, 1])
            e = e.flip(0) if swap else e
            row[C_ST], row[C_SWAP], row[C_DUP] = sd_st.tolist(), float(swap), float(dup)
            row[C_COS] = F.cosine_similarity(e, p).tolist()
            row[C_LOGN] = (e.norm(dim=-1) / p.norm(dim=-1)).log().abs().tolist()
        rows.append(row)
        prog(i + 1)
    return np.array(rows)


def report(r, title, with_student):
    snr, mix = r[:, C_SNR], r[:, C_MIX]
    subsets = [("all", np.ones(len(r), bool)), ("no noise", ~np.isfinite(snr)),
               ("noise added", np.isfinite(snr)), ("SNR <= 0 dB", np.isfinite(snr) & (snr <= 0))]
    conditions = [("ceiling: enrolled on clean sources", C_CEIL),
                  ("hook check: the ceiling's own embeddings re-injected", C_HOOK)]
    if with_student:
        conditions.append(("drop-in: student on the mixture, no enrollment", C_ST))
    print(f"\n=== {title} | {len(r)} mixtures, both speakers ===")
    for name, col in conditions:
        sd, sdi = r[:, col], r[:, col] - mix
        print(f"\n--- {name} ---")
        print(f"{'subset':<12} {'n_mix':>6} {'sisdr':>8} {'sisdri':>8} {'median':>8} {'<-5dB':>7} {'improved':>9} {'mix_in':>8}")
        for sname, sel in subsets:
            if sel.sum() == 0:
                continue
            a, b = sd[sel].reshape(-1), sdi[sel].reshape(-1)
            print(f"{sname:<12} {int(sel.sum()):>6} {a.mean():>8.3f} {b.mean():>8.3f} {np.median(b):>8.3f} "
                  f"{(b < -5).mean():>7.1%} {(b > 0).mean():>9.1%} {(a - b).mean():>8.3f}")
    d = np.abs(r[:, C_HOOK] - r[:, C_CEIL])
    print(f"\nhook check: max |delta SI-SDR| {d.max():.2e} dB, mean {d.mean():.2e} dB "
          f"({'OK' if d.max() < HOOK_TOL_DB else 'FAILED'}, tolerance {HOOK_TOL_DB} dB)")
    clean = ~np.isfinite(snr)
    if clean.any():
        c = r[clean][:, C_CEIL].mean()
        print(f"ceiling, no-noise subset: SI-SDR {c:.3f} dB"
              + ("  <-- well below ~10 dB: check the pipeline before running a student" if c < 10 else ""))
    if not with_student:
        return
    sdi_st, dup = r[:, C_ST] - mix, r[:, C_DUP] > 0.5
    print(f"drop-in: swap rate {r[:, C_SWAP].mean():.1%} | duplicate rate {dup.mean():.1%} | SI-SDRi distinct "
          f"{sdi_st[~dup].mean():.3f} dB (n={int((~dup).sum())}) | duplicate {sdi_st[dup].mean():.3f} dB (n={int(dup.sum())})")
    print(f"student vs the extractor's clean-source embedding: cos {r[:, C_COS].mean():.3f} | "
          f"|log norm ratio| {r[:, C_LOGN].mean():.3f}")
    ceil, st = [(r[:, c] - mix).mean() for c in (C_CEIL, C_ST)]
    print(f"SI-SDRi: ceiling {ceil:.3f} -> drop-in {st:.3f} ({st - ceil:+.3f} dB, {st / ceil:.1%} of the ceiling)")


def find_student(name):
    path = os.environ.get("STUDENT_CKPT")
    if path == "none":
        return None
    if path is None:
        found = sorted(glob.glob(f"{student_dir(name)}/best-*.ckpt"))
        if not found:
            print(f"[student] none in {student_dir(name)}: ceiling + hook check only")
            return None
        assert len(found) == 1, f"expected one best-*.ckpt in {student_dir(name)}, found {found}; set STUDENT_CKPT"
        path = found[0]
    return path


if __name__ == "__main__":
    name = os.environ.get("EXTRACTOR", "ps4")
    num_workers = int(os.environ.get("NUM_WORKERS", "8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    path = find_student(name)
    student = load_student(path, device) if path else None
    ext = load_extractor(name, device)

    dm = LibriMixDataModule(data_root=DATA_ROOT, speaker_map_path=SPEAKER_MAP, batch_size=1,
                            num_workers=num_workers, num_speakers=2)
    dm.setup()

    rows = test(ext, student, dm.test_dataset, device, num_workers)
    tag = f"{name}__{Path(path).parent.name if path else 'ceiling'}"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.save(OUT_DIR / f"rows_{tag}.npy", rows)
    report(rows, f"drop-in | extractor {name} | student {path or 'none'}", student is not None)
