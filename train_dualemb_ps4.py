"""
Distil the dual-embedding student into an extractor's enrollment space (EXTRACTOR=ps4 | spk_emb_100 |
spk_emb_causal_100, see extractors.py): the teacher is that extractor's own frozen ECAPA path on each clean
source, the student sees only the noisy two-speaker mixture.

  targets   raw 192-d embeddings of source 1 and source 2 from the extractor's own front end (edge-trimmed, one
            utterance at a time; PS4 also peak-normalises)
  loss      permutation-invariant over the two heads: per pair (1 - cos) + NORM_WEIGHT * log(|pred| / |target|)^2,
            the permutation with the lower total is kept. Direction and norm are both fitted because every
            extractor fuses the raw embedding by multiplication.
  init      body (WavLM, projector, ASP) from the WavLM-space student (STUDENT_INIT); the two 192-d output
            heads are new and get a higher learning rate. INIT=none starts from pretrained WavLM only.
  data      wesep LibriMixDataModule: Libri2Mix ovl50to80 train-360 (+ noise), dev for validation, the same
            pipeline as the test.

Logs to wandb (project WANDB_PROJECT, one run per extractor, continued on resume); WANDB=0 turns it off.

Usage (DDP; resumes from last.ckpt in extractors.student_dir(EXTRACTOR) if present):
  python train_dualemb_ps4.py                          # EXTRACTOR=ps4
  EXTRACTOR=spk_emb_100 python train_dualemb_ps4.py
Then: EXTRACTOR=<same> python test_ps4_dropin.py
"""
import os

import pytorch_lightning as pl
from pytorch_lightning.loggers import WandbLogger
import torch
import torch.nn.functional as F
from torch.optim.lr_scheduler import ReduceLROnPlateau

from extractors import load_encoder, student_dir
from ps4_common import STUDENT_INIT, DualStudentPS4
from test_dpccn_systems import DATA_ROOT, SPEAKER_MAP, LibriMixDataModule
from train_dpcnn import LogProgress

NORM_WEIGHT = 1.0
WANDB_PROJECT = "wesep_dropin_RealTSE_DualEmb"


def pit_loss(pred, tgt, norm_weight=NORM_WEIGHT):
    """pred, tgt [B, 2, D] -> (loss, mean cos, mean |log norm ratio|) under the better of the two permutations."""
    def pair(p, t):                                                  # -> 3 x [B, 2]
        cos = F.cosine_similarity(p, t, dim=-1)
        log_ratio = p.norm(dim=-1).clamp(min=1e-8).log() - t.norm(dim=-1).clamp(min=1e-8).log()
        return 1 - cos + norm_weight * log_ratio.pow(2), cos, log_ratio.abs()

    same, swap = pair(pred, tgt), pair(pred, tgt.flip(1))
    swapped = (swap[0].mean(1) < same[0].mean(1))[:, None]          # [B, 1]
    loss, cos, log_ratio = (torch.where(swapped, b, a) for a, b in zip(same, swap))
    return loss.mean(), cos.mean(), log_ratio.mean()


class DistillPS4(pl.LightningModule):
    def __init__(self, lr=1e-4, head_lr=1e-3, init=STUDENT_INIT, extractor="ps4"):
        super().__init__()
        self.save_hyperparameters()
        self.student = DualStudentPS4(init=init)
        self.teacher = load_encoder(extractor)   # only the extractor's enrollment encoder is kept

    def forward(self, mix):
        return self.student(mix)

    def step(self, batch, stage):
        mix, source, _ = batch                                         # [B, T], [B, 2, T], zero-padded
        L = min(mix.shape[-1], source.shape[-1])
        mix, source = mix[..., :L], source[..., :L]
        tgt = self.teacher.embed_sources(source)                       # [B, 2, 192]
        loss, cos, log_ratio = pit_loss(self(mix), tgt)
        B = mix.shape[0]
        self.log(f"{stage}/loss", loss, prog_bar=True, on_step=stage == "train", on_epoch=True, sync_dist=True, batch_size=B)
        self.log(f"{stage}/cos", cos, on_epoch=True, sync_dist=True, batch_size=B)
        self.log(f"{stage}/log_norm_err", log_ratio, on_epoch=True, sync_dist=True, batch_size=B)
        return loss

    def training_step(self, batch, batch_idx):
        return self.step(batch, "train")

    def validation_step(self, batch, batch_idx):
        self.step(batch, "val")

    def configure_optimizers(self):
        heads = list(self.student.heads.parameters())
        head_ids = {id(p) for p in heads}
        body = [p for p in self.student.parameters() if p.requires_grad and id(p) not in head_ids]
        optimizer = torch.optim.AdamW([{"params": body, "lr": self.hparams.lr},
                                       {"params": heads, "lr": self.hparams.head_lr}], weight_decay=0.01)
        scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)
        return {"optimizer": optimizer,
                "lr_scheduler": {"scheduler": scheduler, "monitor": "val/loss", "interval": "epoch"}}


if __name__ == "__main__":
    NUM_GPUS, CPUS_PER_TASK = 2, 20
    init = None if os.environ.get("INIT") == "none" else STUDENT_INIT
    extractor = os.environ.get("EXTRACTOR", "ps4")

    dm = LibriMixDataModule(data_root=DATA_ROOT, speaker_map_path=SPEAKER_MAP,
                            batch_size=16,
                            num_workers=CPUS_PER_TASK - 1,  # per GPU process; leave one core for the main process
                            num_speakers=2)
    model = DistillPS4(init=init, extractor=extractor)

    run = f"dualemb_{extractor}"
    logger = False
    if os.environ.get("WANDB", "1") != "0":
        os.makedirs(f"{student_dir(extractor)}/wandb_logs", exist_ok=True)
        logger = WandbLogger(project=WANDB_PROJECT, name=run, id=run, resume="allow",   # same run after a resume
                             save_dir=f"{student_dir(extractor)}/wandb_logs", log_model=False)

    ckpt = pl.callbacks.ModelCheckpoint(
        monitor="val/loss",
        mode="min",
        save_top_k=1,
        filename="best-epoch={epoch}-val_loss={val/loss:.4f}",
        auto_insert_metric_name=False,
        dirpath=student_dir(extractor),
        save_last=True,  # last.ckpt lets a resubmitted job resume after the time limit
    )
    trainer = pl.Trainer(
        strategy="ddp_find_unused_parameters_true",
        accelerator="gpu",
        devices=NUM_GPUS,
        num_nodes=1,
        max_epochs=50,
        logger=logger,
        log_every_n_steps=50,
        callbacks=[ckpt, LogProgress(every_n_steps=100)] +
                  ([pl.callbacks.LearningRateMonitor(logging_interval="epoch")] if logger else []),
        gradient_clip_val=5.0,
        enable_progress_bar=False,
    )
    # resumes from last.ckpt in the checkpoint dir if present, otherwise starts fresh
    trainer.fit(model, datamodule=dm, ckpt_path="last")
