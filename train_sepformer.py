"""Train SepFormer on our Libri2Mix data with a PIT SI-SDR loss, then evaluate on the test set.

Data: the same MyLibri2Mix splits as evaluate_frozen_tse.py
  (Libriuni_05_08/Libri2Mix_ovl50to80/wav16k/min: train-360 / dev / test).
  Train mixes get fresh noise each epoch (p=0.8, freesound bins); dev/test use the fixed
  per-mixture WHAM tt noise, so test numbers are directly comparable to our other models.

Model: SepFormer exactly as speechbrain/sepformer-wsj02mix (encoder k=16/stride 8, 2x
  dual-path blocks of 8+8 transformer layers, K=250). By default the weights are initialised
  from that checkpoint and fine-tuned at 16 kHz (`--scratch` for random init).

Loss: utterance-level PIT on SI-SDR (zero_mean=False, same as our eval):
  loss = -max_perm mean_i SI-SDR(est_i, ref_perm(i)).
Train on random fixed-length crops; validate on full-length dev mixtures (SI-SDRi, PIT).
After training, the best checkpoint (by dev SI-SDRi) is scored on the full test set:
per-utterance CSV + summary (all / noisy / clean), same metric as benchmark_sepformer.py.

Usage:
  python train_sepformer.py --out /tmp/sidcs/turbo/sidcs_backup/model_ckpts/sepformer_ft [--devices 1]
  python train_sepformer.py --out ... --test_only --ckpt path/to/best.ckpt     # eval only
  python train_sepformer.py --out ... --smoke                                 # 2-step sanity run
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
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from torch.utils.data import DataLoader, Subset
from torchmetrics.functional.audio import scale_invariant_signal_distortion_ratio as si_sdr
from speechbrain.lobes.models.dual_path import Encoder, Decoder, Dual_Path_Model, SBTransformerBlock

from dataset.dataloader import MyLibri2Mix
from benchmark_sepformer import pit_sisdr, is_noisy

DATA = "/tmp/sidcs/turbo/sidcs_backup/datasets/LibriMix/LibriMix/Libriuni_05_08/Libri2Mix_ovl50to80/wav16k/min/metadata"
META = {s: f"{DATA}/mixture_{s}_mix_clean.csv" for s in ("train-360", "dev", "test")}
SPEAKER_MAP = f"{DATA}/train360_mapping.json"
PRETRAINED = os.path.expanduser("~/wesep/pretrained_models/sepformer-wsj02mix")
SR = 16000


# ----------------------------------------------------------------------------- model
class SepFormer(nn.Module):
    """speechbrain/sepformer-wsj02mix architecture. forward: [B, T] -> [B, 2, T]."""

    def __init__(self, num_spks=2, dropout=0.0):
        super().__init__()
        self.num_spks = num_spks
        blk = lambda: SBTransformerBlock(num_layers=8, d_model=256, nhead=8, d_ffn=1024, dropout=dropout,
                                         use_positional_encoding=True, norm_before=True)
        self.encoder = Encoder(kernel_size=16, out_channels=256)
        self.masknet = Dual_Path_Model(num_spks=num_spks, in_channels=256, out_channels=256, num_layers=2, K=250,
                                       intra_model=blk(), inter_model=blk(), norm="ln",
                                       linear_layer_after_inter_intra=False, skip_around_intra=True)
        self.decoder = Decoder(in_channels=256, out_channels=1, kernel_size=16, stride=8, bias=False)

    def load_pretrained(self, d=PRETRAINED):
        if not os.path.exists(os.path.join(d, "masknet.ckpt")):
            from speechbrain.inference.separation import SepformerSeparation  # downloads the checkpoint
            SepformerSeparation.from_hparams(source="speechbrain/sepformer-wsj02mix", savedir=d)
        for name in ("encoder", "masknet", "decoder"):
            getattr(self, name).load_state_dict(torch.load(os.path.join(d, f"{name}.ckpt"), map_location="cpu"))

    def forward(self, mix):
        T = mix.shape[-1]
        w = self.encoder(mix)                                    # [B, N, L]
        m = self.masknet(w)                                      # [S, B, N, L]
        h = w.unsqueeze(0) * m
        est = torch.stack([self.decoder(h[i]).reshape(mix.shape[0], -1) for i in range(self.num_spks)], 1)
        return F.pad(est, (0, T - est.shape[-1])) if est.shape[-1] < T else est[..., :T]


# ----------------------------------------------------------------------------- loss
def pit_sisdr_loss(est, ref):
    """Utterance-level PIT on SI-SDR for 2 sources. est, ref: [B, 2, T]. Returns (loss, best SI-SDR [B])."""
    est, ref = est.float(), ref.float()
    s = si_sdr(est[:, :, None].expand(-1, -1, 2, -1), ref[:, None].expand(-1, 2, -1, -1), zero_mean=False)  # [B,2,2]
    best = torch.maximum(s[:, 0, 0] + s[:, 1, 1], s[:, 0, 1] + s[:, 1, 0]) / 2
    return -best.mean(), best


# ----------------------------------------------------------------------------- data
class RandomCrop:
    """Collate for training: crop every item of the batch to the same random segment.
    Segment length = min(seg_len, shortest item in batch), so no zero padding enters the loss."""

    def __init__(self, seg_len):
        self.seg_len = seg_len

    def __call__(self, batch):
        mixes, srcs, _ = zip(*batch)
        L = min(self.seg_len, min(m.shape[-1] for m in mixes))
        out_m, out_s = [], []
        for m, s in zip(mixes, srcs):
            st = random.randint(0, m.shape[-1] - L)
            out_m.append(m[st:st + L]); out_s.append(s[:, st:st + L])
        return torch.stack(out_m), torch.stack(out_s)


def full_length(batch):  # batch_size=1, no cropping
    mix, src, _ = batch[0]
    return mix[None], src[None]


# ----------------------------------------------------------------------------- lightning
class LitSepFormer(pl.LightningModule):
    def __init__(self, lr=1.5e-4, scratch=False, dropout=0.0, max_epochs=50):
        super().__init__()
        self.save_hyperparameters()
        self.model = SepFormer(dropout=dropout)
        if not scratch:
            self.model.load_pretrained()

    def forward(self, mix):
        return self.model(mix)

    def training_step(self, batch, _):
        mix, src = batch
        loss, best = pit_sisdr_loss(self(mix), src)
        self.log("train/loss", loss, prog_bar=True, on_step=True, on_epoch=True, sync_dist=True, batch_size=mix.shape[0])
        return loss

    def validation_step(self, batch, _):
        mix, src = batch                                         # [1, T], [1, 2, T]
        est = self(mix).float()
        s, si, _ = pit_sisdr(est[0], src[0].float(), mix[0].float())
        self.log("val/si_sdr", s, on_epoch=True, sync_dist=True, batch_size=1)
        self.log("val/si_sdri", si, on_epoch=True, prog_bar=True, sync_dist=True, batch_size=1)

    def configure_optimizers(self):
        opt = torch.optim.Adam(self.parameters(), lr=self.hparams.lr)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=2)
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sched, "monitor": "val/si_sdri", "interval": "epoch"}}


# ----------------------------------------------------------------------------- test
@torch.no_grad()
def run_test(model, out_dir, device, limit=None):
    model = model.to(device).eval()
    ds = MyLibri2Mix(META["test"], SPEAKER_MAP, num_speakers=2, split="test")
    idx = list(range(len(ds)))[:limit] if limit else range(len(ds))
    rows, t0 = [], time.time()
    for k, i in enumerate(idx):
        mix, src, _ = ds[i]
        est = model(mix[None].to(device)).float().cpu()[0]
        s, si, base = pit_sisdr(est, src, mix)
        mid = ds.metadata.iloc[i]["mixture_ID"]
        rows.append({"mixture_ID": mid, "noisy": int(is_noisy(mid, ds.noise_prob)), "seconds": f"{mix.shape[-1]/SR:.3f}",
                     "sisdr": f"{s:.4f}", "sisdri": f"{si:.4f}", "sisdr_mix": f"{base:.4f}"})
        if (k + 1) % 250 == 0:
            print(f"[test] {k+1}/{len(idx)}  {(time.time()-t0)/(k+1):.3f}s/utt", flush=True)

    with open(os.path.join(out_dir, "test_per_utt.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    mean = lambda rs, k: sum(float(r[k]) for r in rs) / len(rs) if rs else float("nan")
    lines = [f"SepFormer (trained, PIT SI-SDR) on Libri2Mix ovl50to80 test @16k, {len(rows)} mixtures",
             f"{'subset':<20}{'n':>6}{'SI-SDRi':>10}{'SI-SDR':>10}{'mix SI-SDR':>12}"]
    for name, rs in [("all", rows), ("noisy (WHAM added)", [r for r in rows if r["noisy"] == 1]),
                     ("clean", [r for r in rows if r["noisy"] == 0])]:
        lines.append(f"{name:<20}{len(rs):>6}{mean(rs,'sisdri'):>10.2f}{mean(rs,'sisdr'):>10.2f}{mean(rs,'sisdr_mix'):>12.2f}")
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(out_dir, "test_summary.txt"), "w") as fh:
        fh.write(text + "\n")


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="checkpoints + test results go here")
    ap.add_argument("--scratch", action="store_true", help="random init instead of sepformer-wsj02mix weights")
    ap.add_argument("--lr", type=float, default=None, help="default 5e-5 fine-tune / 1.5e-4 scratch")
    ap.add_argument("--batch_size", type=int, default=4, help="per GPU")
    ap.add_argument("--seg_sec", type=float, default=4.0, help="training crop length (s)")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--devices", type=int, default=1)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--precision", default="bf16-mixed", help="bf16-mixed | 32")
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--grad_clip", type=float, default=5.0)
    ap.add_argument("--val_limit", type=int, default=1000, help="dev mixtures per validation (0 = all 3000)")
    ap.add_argument("--limit_train_batches", type=float, default=1.0)
    ap.add_argument("--resume", default=None, help="Lightning ckpt to resume training from")
    ap.add_argument("--test_only", action="store_true")
    ap.add_argument("--ckpt", default=None, help="checkpoint for --test_only (default: <out>/best.ckpt)")
    ap.add_argument("--test_limit", type=int, default=None)
    ap.add_argument("--smoke", action="store_true", help="2 train steps, 2 val, 4 test mixtures")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    pl.seed_everything(42, workers=True)
    torch.set_float32_matmul_precision("high")
    lr = args.lr or (1.5e-4 if args.scratch else 5e-5)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if args.smoke:
        args.limit_train_batches, args.val_limit, args.test_limit, args.epochs = 2, 2, 4, 1

    if not args.test_only:
        train_ds = MyLibri2Mix(META["train-360"], SPEAKER_MAP, num_speakers=2, split="train")
        val_ds = MyLibri2Mix(META["dev"], SPEAKER_MAP, num_speakers=2, split="val")
        if args.val_limit:
            val_ds = Subset(val_ds, range(min(args.val_limit, len(val_ds))))
        pw = args.num_workers > 0
        train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
                              collate_fn=RandomCrop(int(args.seg_sec * SR)), drop_last=True, persistent_workers=pw,
                              pin_memory=True)
        val_dl = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=max(1, args.num_workers // 2),
                            collate_fn=full_length, persistent_workers=pw)

        lit = LitSepFormer(lr=lr, scratch=args.scratch, dropout=args.dropout, max_epochs=args.epochs)
        ckpt_cb = pl.callbacks.ModelCheckpoint(dirpath=args.out, filename="best", monitor="val/si_sdri", mode="max",
                                               save_top_k=1, save_last=True)
        trainer = pl.Trainer(
            accelerator="gpu" if device == "cuda" else "cpu",
            devices=args.devices if device == "cuda" else 1,
            strategy="ddp" if args.devices > 1 else "auto",
            precision=args.precision if device == "cuda" else "32",
            max_epochs=args.epochs,
            gradient_clip_val=args.grad_clip,
            limit_train_batches=args.limit_train_batches,
            callbacks=[ckpt_cb, pl.callbacks.LearningRateMonitor("epoch")],
            logger=pl.loggers.CSVLogger(args.out, name="logs"),
            log_every_n_steps=50,
        )
        trainer.fit(lit, train_dl, val_dl, ckpt_path=args.resume)
        if not trainer.is_global_zero:
            return
        args.ckpt = ckpt_cb.best_model_path or os.path.join(args.out, "last.ckpt")
        print(f"best checkpoint: {args.ckpt}  (val/si_sdri={ckpt_cb.best_model_score})")

    ckpt = args.ckpt or os.path.join(args.out, "best.ckpt")
    lit = LitSepFormer.load_from_checkpoint(ckpt, map_location="cpu", scratch=True)  # weights come from ckpt
    run_test(lit.model, args.out, device, limit=args.test_limit)


if __name__ == "__main__":
    main()
