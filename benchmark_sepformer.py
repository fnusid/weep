"""Benchmark speechbrain/sepformer-wsj02mix on the wesep Libri2Mix test split.

Uses the same MyLibri2Mix test set as evaluate_frozen_tse.py
(Libriuni_05_08/Libri2Mix_ovl50to80/wav16k/min, mixture_test_mix_clean.csv,
WHAM tt noise added to ~80% of mixtures with the fixed per-mixture seed), so the
noisy mixtures are identical to the ones our models are scored on.

SepFormer-wsj02mix is an 8 kHz model: the 16 kHz mixture is resampled to 8 kHz,
separated, and the two estimates are scored
  * at 16 kHz (estimates upsampled back; comparable to our 16 kHz models), and
  * at 8 kHz  (references downsampled; the model's native rate).
SI-SDR uses zero_mean=False like evaluate_frozen_tse.py, with one-to-one PIT per
mixture. SI-SDRi = SI-SDR(est, ref) - SI-SDR(mix, ref), averaged over both sources.
Each mixture is processed on its own (no batch zero-padding).

Usage:
  python benchmark_sepformer.py --out results/sepformer_wsj02mix [--device cuda]
      [--limit N] [--shard i --num_shards k]
  python benchmark_sepformer.py --out results/sepformer_wsj02mix --summarize
"""
import argparse
import csv
import os
import random
import sys
import time
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import torchaudio.functional as AF
from torchmetrics.functional.audio import scale_invariant_signal_distortion_ratio as si_sdr

from dataset.dataloader import MyLibri2Mix, EVAL_NOISE_SEED

DATA = "/tmp/sidcs/turbo/sidcs_backup/datasets/LibriMix/LibriMix/Libriuni_05_08/Libri2Mix_ovl50to80/wav16k/min/metadata"
TEST_META = f"{DATA}/mixture_test_mix_clean.csv"
SPEAKER_MAP = f"{DATA}/train360_mapping.json"
FIELDS = ["mixture_ID", "noisy", "seconds",
          "sisdr_16k", "sisdri_16k", "sisdr_mix_16k",
          "sisdr_8k", "sisdri_8k", "sisdr_mix_8k"]


def pit_sisdr(est, ref, mix):
    """est, ref: [2, T]; mix: [T]. Returns (mean SI-SDR, mean SI-SDRi, mean mix SI-SDR) in dB."""
    s = torch.stack([si_sdr(est[i], ref[j], zero_mean=False) for i in range(2) for j in range(2)]).view(2, 2)
    keep, swap = s[0, 0] + s[1, 1], s[0, 1] + s[1, 0]
    best = (keep if keep >= swap else swap) / 2
    base = si_sdr(mix.expand_as(ref), ref, zero_mean=False).mean()
    return best.item(), (best - base).item(), base.item()


def is_noisy(mixture_id, noise_prob):
    # Same first draw MyLibri2Mix makes to decide whether this test mixture gets noise.
    return random.Random(f"{EVAL_NOISE_SEED}-{mixture_id}").random() < noise_prob


def summarize(out_dir):
    rows = []
    for f in sorted(os.listdir(out_dir)):
        if f.startswith("per_utt") and f.endswith(".csv"):
            with open(os.path.join(out_dir, f)) as fh:
                rows += list(csv.DictReader(fh))
    if not rows:
        print("no results yet"); return
    def mean(rs, k):
        return sum(float(r[k]) for r in rs) / len(rs) if rs else float("nan")
    groups = [("all", rows),
              ("noisy (WHAM added)", [r for r in rows if r["noisy"] == "1"]),
              ("clean", [r for r in rows if r["noisy"] == "0"])]
    lines = [f"SepFormer (speechbrain/sepformer-wsj02mix) on Libri2Mix ovl50to80 test, {len(rows)} mixtures",
             f"{'subset':<20}{'n':>6}{'SI-SDRi@16k':>13}{'SI-SDR@16k':>12}{'SI-SDRi@8k':>12}{'SI-SDR@8k':>11}{'mix SI-SDR':>12}"]
    for name, rs in groups:
        lines.append(f"{name:<20}{len(rs):>6}{mean(rs,'sisdri_16k'):>13.2f}{mean(rs,'sisdr_16k'):>12.2f}"
                     f"{mean(rs,'sisdri_8k'):>12.2f}{mean(rs,'sisdr_8k'):>11.2f}{mean(rs,'sisdr_mix_16k'):>12.2f}")
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(out_dir, "summary.txt"), "w") as fh:
        fh.write(text + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--savedir", default=os.path.expanduser("~/wesep/pretrained_models/sepformer-wsj02mix"))
    ap.add_argument("--summarize", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.summarize:
        summarize(args.out); return

    from speechbrain.inference.separation import SepformerSeparation
    model = SepformerSeparation.from_hparams(source="speechbrain/sepformer-wsj02mix", savedir=args.savedir,
                                             run_opts={"device": args.device})
    model.eval()

    ds = MyLibri2Mix(TEST_META, SPEAKER_MAP, num_speakers=2, split="test")
    idx = list(range(len(ds)))[args.shard::args.num_shards]
    if args.limit:
        idx = idx[:args.limit]

    out_csv = os.path.join(args.out, f"per_utt_shard{args.shard}of{args.num_shards}.csv")
    done = set()
    if os.path.exists(out_csv):
        with open(out_csv) as fh:
            done = {r["mixture_ID"] for r in csv.DictReader(fh)}
    fh = open(out_csv, "a", newline="")
    w = csv.DictWriter(fh, fieldnames=FIELDS)
    if not done:
        w.writeheader()

    t0, n = time.time(), 0
    for k, i in enumerate(idx):
        mid = ds.metadata.iloc[i]["mixture_ID"]
        if mid in done:
            continue
        mix, src, _ = ds[i]                       # [T], [2, T] at 16 kHz
        T = mix.shape[-1]
        mix8 = AF.resample(mix, 16000, 8000)
        with torch.no_grad():
            est8 = model.separate_batch(mix8[None].to(args.device))[0].T.cpu()  # [2, T8]
        T8 = mix8.shape[-1]
        est8 = est8[:, :T8] if est8.shape[-1] >= T8 else torch.nn.functional.pad(est8, (0, T8 - est8.shape[-1]))
        est16 = AF.resample(est8, 8000, 16000)
        est16 = est16[:, :T] if est16.shape[-1] >= T else torch.nn.functional.pad(est16, (0, T - est16.shape[-1]))
        src8 = AF.resample(src, 16000, 8000)[:, :T8]

        s16, si16, m16 = pit_sisdr(est16, src, mix)
        s8, si8, m8 = pit_sisdr(est8, src8, mix8)
        w.writerow({"mixture_ID": mid, "noisy": int(is_noisy(mid, ds.noise_prob)), "seconds": f"{T/16000:.3f}",
                    "sisdr_16k": f"{s16:.4f}", "sisdri_16k": f"{si16:.4f}", "sisdr_mix_16k": f"{m16:.4f}",
                    "sisdr_8k": f"{s8:.4f}", "sisdri_8k": f"{si8:.4f}", "sisdr_mix_8k": f"{m8:.4f}"})
        n += 1
        if n % 25 == 0:
            fh.flush()
            el = time.time() - t0
            print(f"[shard {args.shard}] {k+1}/{len(idx)}  {el/n:.2f}s/utt  eta {(len(idx)-k-1)*el/n/60:.1f} min", flush=True)
    fh.close()
    print(f"[shard {args.shard}] done ({n} new)")
    summarize(args.out)


if __name__ == "__main__":
    main()
