"""
PS4's own inference.py (https://huggingface.co/TaurenMountain/PS4), run unmodified from its CLI in batch mode,
on our test data, enrolled on each clean source: the source-enrollment ceiling through PS4's released script.

  export  the test split exactly as test_dpccn_systems.py sees it (LibriMixDataModule, batch_size=1: noise and
          SNR seeded by mixture ID) -> OUT/mix/<id>.wav and OUT/enroll_s{1,2}/<id>.wav (each clean source, edge
          silence trimmed), 32-bit float so nothing is clipped or quantised; OUT/manifest.csv lists the ids.
  run     python inference.py --checkpoint PS4_CKPT --mix-dir OUT/mix --enroll-dir OUT/enroll_sK --output-dir OUT/est_sK
          for K = 1, 2 (PS4's batch mode pairs mixture and enrollment by filename; its load_audio peak-normalises
          both)
  score   the references are re-read from the same dataset items: SI-SDR of est_sK against source K (true order),
          SI-SDRi against the mixture; same tables as test_dpccn_systems.py, per-mixture scores in OUT/scores.csv

Usage:
  python ps4_inference_eval.py                       # all 3,000 test mixtures, PS4's --device auto
  N_TEST=20 DEVICE=cpu python ps4_inference_eval.py  # quick check
A stage is skipped when its outputs are already complete; delete OUT to redo everything.
"""
import csv
import datetime
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torchaudio
from torch.utils.data import DataLoader, Subset
from torchmetrics.functional.audio import scale_invariant_signal_distortion_ratio as si_sdr

from ps4_common import PS4_CKPT, PS4_INFERENCE, SR
from test_dpccn_systems import DATA_ROOT, SPEAKER_MAP, LibriMixDataModule, trim_edges
from dataset.dataloader import librimix_collate

OUT = Path(os.environ.get("OUT", Path(__file__).resolve().parent / "analysis" / "ps4_inference"))
ETA_PRINT_INTERVAL = 30  # seconds


def items(dataset, n, num_workers):
    """-> (mixture ID, mix [T], sources [2, T]) for the first n test mixtures, cropped to a common length."""
    loader = DataLoader(Subset(dataset, range(n)), batch_size=1, num_workers=num_workers,
                        collate_fn=librimix_collate)   # no padding: same audio as test_dpccn_systems.py
    t0 = last = time.time()
    for i, (mix, source, _) in enumerate(loader):
        L = min(mix.shape[-1], source.shape[-1])
        yield dataset.metadata.iloc[i]["mixture_ID"], mix[0, :L].float(), source[0, :, :L].float()
        now = time.time()
        if i + 1 == n or now - last >= ETA_PRINT_INTERVAL:
            last, el = now, now - t0
            print(f"[data] {i + 1}/{n} | elapsed {datetime.timedelta(seconds=int(el))} | "
                  f"ETA {datetime.timedelta(seconds=int(el / (i + 1) * (n - i - 1)))}", file=sys.stderr, flush=True)


def save(path, wav):
    torchaudio.save(str(path), wav[None], SR, encoding="PCM_F", bits_per_sample=32)


def export(dataset, n, num_workers):
    manifest = OUT / "manifest.csv"
    if manifest.exists() and len(manifest.read_text().split()) == n:
        print(f"[export] {manifest} has {n} mixtures, skipping")
        return manifest.read_text().split()
    for d in ("mix", "enroll_s1", "enroll_s2"):
        (OUT / d).mkdir(parents=True, exist_ok=True)
    ids = []
    for mid, mix, source in items(dataset, n, num_workers):
        save(OUT / "mix" / f"{mid}.wav", mix)
        for k in range(2):
            save(OUT / f"enroll_s{k + 1}" / f"{mid}.wav", trim_edges(source[k]))
        ids.append(mid)
    manifest.write_text("\n".join(ids) + "\n")
    return ids


def run(ids, device):
    for k in (1, 2):
        est = OUT / f"est_s{k}"
        if est.exists() and all((est / f"{mid}.wav").exists() for mid in ids):
            print(f"[run] {est} is complete, skipping")
            continue
        cmd = [sys.executable, "-I", PS4_INFERENCE, "--checkpoint", PS4_CKPT, "--mix-dir", str(OUT / "mix"),
               "--enroll-dir", str(OUT / f"enroll_s{k}"), "--output-dir", str(est), "--device", device]
        print("[run]", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True, cwd=OUT)


def score(dataset, ids, num_workers):
    rows = []
    for mid, mix, source in items(dataset, len(ids), num_workers):
        est = torch.stack([torchaudio.load(str(OUT / f"est_s{k}" / f"{mid}.wav"))[0][0] for k in (1, 2)])
        L = min(est.shape[-1], mix.shape[-1])
        mix, ref, est = mix[:L], source[:, :L], est[:, :L]
        sd, sd_mix = si_sdr(est, ref), si_sdr(mix[None].expand(2, L), ref)
        noise = mix - ref.sum(0)
        snr = float("inf") if noise.abs().max() <= 1e-4 else \
            float(10 * torch.log10(ref.sum(0).pow(2).mean() / noise.pow(2).mean()))
        rows.append([mid, snr, *sd.tolist(), *(sd - sd_mix).tolist()])
    with open(OUT / "scores.csv", "w", newline="") as f:
        csv.writer(f).writerows([["mixture_ID", "snr", "sisdr_s1", "sisdr_s2", "sisdri_s1", "sisdri_s2"], *rows])
    return np.array([r[1:] for r in rows], dtype=np.float64)


def report(r):
    snr, sd, sdi = r[:, 0], r[:, 1:3], r[:, 3:5]
    print(f"\n=== PS4 inference.py, enrolled on clean sources | {len(r)} mixtures, both speakers | true order ===")
    subsets = [("all", np.ones(len(r), bool)), ("no noise", ~np.isfinite(snr)),
               ("noise added", np.isfinite(snr)), ("SNR <= 0 dB", np.isfinite(snr) & (snr <= 0))]
    print(f"{'subset':<12} {'n_mix':>6} {'sisdr':>8} {'sisdri':>8} {'median':>8} {'<-5dB':>7} {'improved':>9} {'mix_in':>8}")
    for name, sel in subsets:
        if sel.sum() == 0:
            continue
        a, b = sd[sel].reshape(-1), sdi[sel].reshape(-1)
        print(f"{name:<12} {int(sel.sum()):>6} {a.mean():>8.3f} {b.mean():>8.3f} {np.median(b):>8.3f} "
              f"{(b < -5).mean():>7.1%} {(b > 0).mean():>9.1%} {(a - b).mean():>8.3f}")
    print(f"per-mixture scores: {OUT / 'scores.csv'}")


if __name__ == "__main__":
    num_workers = int(os.environ.get("NUM_WORKERS", "8"))
    device = os.environ.get("DEVICE", "auto")

    dm = LibriMixDataModule(data_root=DATA_ROOT, speaker_map_path=SPEAKER_MAP, batch_size=1,
                            num_workers=num_workers, num_speakers=2)
    dm.setup()
    n = int(os.environ.get("N_TEST", "0")) or len(dm.test_dataset)

    ids = export(dm.test_dataset, n, num_workers)
    run(ids, device)
    report(score(dm.test_dataset, ids, num_workers))
