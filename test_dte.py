"""
Diarize-then-enroll (DTE) vs the drop-in student, through one frozen extractor (EXTRACTOR, extractors.py), on the
same test mixtures as test_ps4_dropin.py (batch_size=1, noise seeded by mixture ID).

Per mixture:
  ceiling   the extractor as released, enrolled on each clean source (edge-trimmed), true order
  student   the drop-in student on the mixture -> both heads injected through the hook, waveform PIT
  dte       pyannote/speaker-diarization-3.1 (num_speakers=2) on the mixture; per diarized speaker, the frames
            where it is alone (too little solo speech -> all of its speech, pyannote_seg_teacher's fallback),
            mixture audio cropped + concatenated, is the enrollment for the extractor's released forward (its own
            encoder). Waveform PIT over the estimates; a speaker left without an estimate gets the mixture passed
            through (SI-SDRi = 0), as in eval_ovl_testset_vs_pyannote.py.
The pyannote pieces (pipeline loading, mtse compatibility shims, padding fix, activity) come from
wavlm_dual_embedding/eval_alone_sweep_vs_pyannote.py, unchanged.

Usage (1 GPU; pyannote's models load from the local cache, HF_HUB_OFFLINE=1, or set HF_TOKEN):
  EXTRACTOR=spk_emb_100 python test_dte.py                  # student: best-*.ckpt in student_dir(EXTRACTOR)
  EXTRACTOR=spk_emb_100 STUDENT_CKPT=/path/x.ckpt python test_dte.py
  N_TEST=20 ...                                            # smoke test
"""
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchmetrics.functional.audio import scale_invariant_signal_distortion_ratio as si_sdr

from extractors import load_extractor
from ps4_common import load_student
from test_dpccn_systems import DATA_ROOT, SPEAKER_MAP, LibriMixDataModule
from test_dpccn_systems_residual import si_matrix, pit
from test_ps4_dropin import OUT_DIR, Progress, find_student
from dataset.dataloader import librimix_collate

sys.path.append("/home/sidcs/wavlm_dual_embedding")
import eval_alone_sweep_vs_pyannote as E   # noqa: E402  (after sys.path; top-level imports are numpy/torch only)

MIN_SOLO_SEC = 0.1   # eval_ovl_testset_vs_pyannote.py --min_solo_sec default

# per-mixture row layout
C_SNR, C_MIX, C_CEIL, C_ST, C_ST_DUP, C_DTE, C_DTE_DUP, C_DTE_N, C_DTE_FB, C_DTE_LABELS = \
    0, slice(1, 3), slice(3, 5), slice(5, 7), 7, slice(8, 10), 10, 11, 12, 13
N_COLS = 14


def dte_enrollments(pspace, mix_np):
    """-> (enrollment waveforms [np], how many fell back to all of the speaker's speech, n diarized labels)."""
    _, _, n_labels, act = pspace.diarize(mix_np, exclude_overlap=True)
    n = len(mix_np) // E.HOP
    mixc, min_frames = mix_np[: n * E.HOP], max(int(round(MIN_SOLO_SEC * E.SR / E.HOP)), 1)
    enrolls, fallbacks = [], 0
    for l in range(len(act)):
        alone = act[l] & ~np.delete(act, l, 0).any(0)
        use, fb = (alone, 0) if alone.sum() >= min_frames else (act[l], 1)
        if use.sum() >= min_frames:
            enrolls.append(mixc[np.repeat(use[:n], E.HOP)])
            fallbacks += fb
    return enrolls, fallbacks, n_labels


def assign(est, ref, sd_mix):
    """est [n, L] (n = 0..), ref [2, L] -> (SI-SDR per source [2], duplicate flag). Waveform PIT; with fewer than
    two estimates the uncovered source gets the mixture (SI-SDRi = 0); more than two: the best pair."""
    if len(est) == 0:
        return sd_mix.clone(), False
    if len(est) == 1:
        s = si_sdr(est.expand(2, -1), ref)
        k = int(s.argmax())
        out = sd_mix.clone()
        out[k] = s[k]
        return out, False
    best = None
    for a in range(len(est)):
        for b in range(a + 1, len(est)):
            sd, dup = pit(si_matrix(est[[a, b]], ref))
            if best is None or sd.sum() > best[0].sum():
                best = (sd, dup)
    return best


@torch.no_grad()
def test(ext, student, pspace, dataset, device, num_workers):
    n = int(os.environ.get("N_TEST", "0")) or len(dataset)
    loader = DataLoader(Subset(dataset, range(n)), batch_size=1, num_workers=num_workers,
                        collate_fn=librimix_collate)   # no padding: same audio as test_dpccn_systems.py
    rows, prog = [], Progress("test", n)
    for i, (mix, source, _) in enumerate(loader):
        mix = mix.to(device).reshape(1, -1)
        L = min(mix.shape[-1], source.shape[-1])
        mix, ref = mix[..., :L], source[0, :, :L].to(device).float()

        ceil = torch.cat([ext.enrolled(mix, ref[k]) for k in range(2)])
        st = ext.extract(mix, student(mix)[0].float()) if student is not None else None
        enrolls, fallbacks, n_labels = dte_enrollments(pspace, mix[0].cpu().numpy())
        dte = [ext.enrolled(mix, torch.from_numpy(w).to(device).float()) for w in enrolls]

        L = min(L, ceil.shape[-1], *(o.shape[-1] for o in ([st] if st is not None else []) + dte))
        mix, ref, ceil = mix[:, :L], ref[:, :L], ceil[:, :L]
        sd_mix = si_sdr(mix.float().expand(2, L), ref)
        row = np.full(N_COLS, np.nan)
        noise = mix[0] - ref.sum(0)
        row[C_SNR] = float("inf") if noise.abs().max() <= 1e-4 else \
            float(10 * torch.log10(ref.sum(0).pow(2).mean() / noise.pow(2).mean()))
        row[C_MIX], row[C_CEIL] = sd_mix.tolist(), si_sdr(ceil, ref).tolist()
        if st is not None:
            sd, dup = pit(si_matrix(st[:, :L], ref))
            row[C_ST], row[C_ST_DUP] = sd.tolist(), float(dup)
        sd, dup = assign(torch.cat(dte)[:, :L] if dte else torch.zeros(0, L, device=device), ref, sd_mix)
        row[C_DTE], row[C_DTE_DUP] = sd.tolist(), float(dup)
        row[C_DTE_N], row[C_DTE_FB], row[C_DTE_LABELS] = len(dte), fallbacks, n_labels
        rows.append(row)
        prog(i + 1)
    return np.array(rows)


def report(r, title, with_student):
    snr, mix = r[:, C_SNR], r[:, C_MIX]
    subsets = [("all", np.ones(len(r), bool)), ("no noise", ~np.isfinite(snr)),
               ("noise added", np.isfinite(snr)), ("SNR <= 0 dB", np.isfinite(snr) & (snr <= 0))]
    conditions = [("ceiling: enrolled on clean sources", C_CEIL)]
    if with_student:
        conditions.append(("drop-in student: no enrollment", C_ST))
    conditions.append(("diarize-then-enroll: pyannote 3.1 solo regions -> extractor's own encoder", C_DTE))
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
    n_est = r[:, C_DTE_N]
    print(f"\nDTE: 2 enrollments on {(n_est >= 2).mean():.1%} of mixtures, 1 on {(n_est == 1).mean():.1%}, "
          f"none on {(n_est == 0).mean():.1%} | pyannote found 2 speakers on {(r[:, C_DTE_LABELS] == 2).mean():.1%} | "
          f"fallback to all speech for {r[:, C_DTE_FB].sum() / max(n_est.sum(), 1):.1%} of enrollments | "
          f"duplicate rate {(r[:, C_DTE_DUP] > 0.5).mean():.1%}")
    gi = {name: (r[:, col] - mix).mean() for name, col in (("ceiling", C_CEIL), ("dte", C_DTE), ("student", C_ST))}
    line = f"SI-SDRi: ceiling {gi['ceiling']:.3f} | DTE {gi['dte']:.3f} ({gi['dte'] / gi['ceiling']:.1%} of ceiling)"
    if with_student:
        line += (f" | student {gi['student']:.3f} ({gi['student'] / gi['ceiling']:.1%}; duplicate rate "
                 f"{(r[:, C_ST_DUP] > 0.5).mean():.1%}) | student - DTE {gi['student'] - gi['dte']:+.3f} dB")
    print(line)


if __name__ == "__main__":
    name = os.environ.get("EXTRACTOR", "spk_emb_100")
    num_workers = int(os.environ.get("NUM_WORKERS", "8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    path = find_student(name)
    student = load_student(path, device) if path else None
    ext = load_extractor(name, device)
    pspace = E.PyannoteSpace(str(device), os.environ.get("HF_TOKEN"))

    dm = LibriMixDataModule(data_root=DATA_ROOT, speaker_map_path=SPEAKER_MAP, batch_size=1,
                            num_workers=num_workers, num_speakers=2)
    dm.setup()

    rows = test(ext, student, pspace, dm.test_dataset, device, num_workers)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.save(OUT_DIR / f"rows_dte_{name}.npy", rows)
    report(rows, f"DTE vs drop-in | extractor {name} | student {path or 'none'}", student is not None)
