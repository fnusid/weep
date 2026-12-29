"""
Fine-tune a DPCCN extractor on 1- and 2-speaker inputs, conditioned on a frozen speaker model's embeddings.
--teacher wavlm (default): the silence-trimmed DPCCN conditioned on the WavLM teacher (job 9559, 2026-12-21).
--teacher wespeaker: the DPCCN conditioned on pyannote's WeSpeaker ResNet34 (VoxCeleb), same recipe. WeSpeaker and
pyannote stay frozen and unchanged; its weights come from that DPCCN's own checkpoint, so no download is needed.
WeSpeaker embeds each clean target over its non-silent extent (models/wespeaker_teacher.py), as in its original training.

Same model, teacher, embed_trimmed(), SI-SDR loss, AdamW 1e-4 and effective batch size (64) as train_dpcnn.py,
which is imported and left unchanged. What differs from the original run:
  data     wavlm_dual_embedding's MyLibri2Mix (the student's data regime): one source dropped at random on some
           inputs; noise on 50 % of inputs, Freesound or WHAM train 50/50 (original: always 2 speakers, Freesound on 80 %)
  target   a speaker who is present: one of the two at random for 2-speaker inputs, chosen per example
           (the original drew one side per batch). An absent speaker is never a target.
  start    weights of epoch 65, new optimizer
0-speaker inputs have no speaker to condition on, so they are left out; the student's presence gate handles them.
The other two keep the student's 25 : 65 ratio.

Validation (Libri2Mix dev, WHAM validation noise, seeded per index): the same 1,000 mixtures as 2-speaker and as
1-speaker inputs, scored before training and after every epoch. All epochs are kept, plus last.ckpt to resume from.
The final epoch is the one with the highest val/select_SI-SDRi: the mean of noisy 1-speaker SI-SDRi and 2-speaker SI-SDRi.
(Noise-free 1-speaker SI-SDR is left out: the target equals the input there, so it is unbounded and would dominate.)
"""
import argparse
import importlib.util
import os
import sys
import types

import numpy as np
import pytorch_lightning as pl
import torch
from pytorch_lightning.loggers import WandbLogger
from torch.utils.data import DataLoader, Subset
from torchmetrics.functional.audio import scale_invariant_signal_distortion_ratio as si_sdr

# train_dpcnn imports SE_metrics (PESQ / STOI / DNSMOS), whose DNSMOS dependency is missing from the packed env.
# Only SI-SDR is used here, so a placeholder stands in for it.
_metrics = types.ModuleType("metrics")
_metrics.SE_metrics = lambda *args, **kwargs: None
sys.modules["metrics"] = _metrics
from train_dpcnn import E2EpSE, LogProgress, embed_trimmed

BACKUP = "/tmp/sidcs/turbo/sidcs_backup"
DATA_ROOT = f"{BACKUP}/datasets/LibriMix/LibriMix"
META = f"{DATA_ROOT}/Libriuni_05_08/Libri2Mix_ovl50to80/wav16k/min/metadata"
NOISE = f"{DATA_ROOT}/noise_files_embedding_model"
TEACHERS = {   # --teacher: (checkpoint to start from, run name)
    "wavlm": (f"{BACKUP}/model_ckpts/pDCCRN_2sp_teacher_emb_wavlm_silence_trim/best-epoch=65-val_separation=0.000.ckpt",
              "pDCCRN_1or2sp_teacher_emb_wavlm_silence_trim"),
    "wespeaker": (f"{BACKUP}/model_ckpts/pDCCRN_2sp_teacher_emb_wespeaker/last.ckpt",   # the extractor of the main table
                  "pDCCRN_1or2sp_teacher_emb_wespeaker"),
}
PYANNOTE_CODE = f"{BACKUP}/codebase/pyannote-audio-dgmse"      # the pyannote-audio 3.3.2 fork (source of WeSpeaker's ResNet)
OVL_V2 = "/home/sidcs/wavlm_dual_embedding/analysis/ovl_testset_v2/ovl_test.npz"   # stored WeSpeaker clean embeddings
P_ONE = 0.25 / (0.25 + 0.65)      # the student's 25 % one-speaker and 65 % two-speaker, without its 10 % zero-speaker

# the student's dataset, loaded by path: `import dataset` here is wesep's own package
_spec = importlib.util.spec_from_file_location("student_dataset", "/home/sidcs/wavlm_dual_embedding/dataset.py")
D = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(D)


class DataModule(pl.LightningDataModule):
    def __init__(self, batch_size, num_workers, n_val=1000, val_batch_size=1):
        super().__init__()
        self.batch_size, self.num_workers, self.n_val, self.val_batch_size = batch_size, num_workers, n_val, val_batch_size

    def setup(self, stage=None):
        kw = dict(speaker_map_path=f"{META}/train360_mapping.json", p_no_speaker=0.0)
        self.train_set = D.MyLibri2Mix(f"{META}/mixture_train-360_mix_clean.csv", split="train", p_one_speaker=P_ONE,
                                       noise_file_path=[f"{NOISE}/freesound_noise_bins.json", f"{NOISE}/wham_tr_noise_bins.json"], **kw)
        self.val_sets = []
        for p_one in (0.0, 1.0):
            ds = D.MyLibri2Mix(f"{META}/mixture_dev_mix_clean.csv", split="val", p_one_speaker=p_one, **kw)
            assert ds.noise_file_path.endswith("wham_cv_noise_bins.json")
            idx = np.sort(np.random.default_rng(0).choice(len(ds), self.n_val, replace=False))
            self.val_sets.append(Subset(ds, idx.tolist()))

    def _loader(self, ds, shuffle, workers, batch_size):
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=workers,
                          collate_fn=D.librimix_collate, persistent_workers=workers > 0)

    def train_dataloader(self):
        return self._loader(self.train_set, True, self.num_workers, self.batch_size)

    def val_dataloader(self):
        # one input at a time, as in the test evaluation: zero-padding in a batch changes the extractor's output
        return [self._loader(ds, False, self.num_workers // 2, self.val_batch_size) for ds in self.val_sets]


class Progress(LogProgress):
    """Lightning hands callbacks the loss divided by accumulate_grad_batches; print the real SI-SDR loss."""

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        outputs = {"loss": outputs["loss"] * trainer.accumulate_grad_batches}
        super().on_train_batch_end(trainer, pl_module, outputs, batch, batch_idx)


def wespeaker_from_ckpt(state):
    """models/wespeaker_teacher.WeSpeakerTeacher with pyannote's WeSpeaker ResNet34, weights from a DPCCN checkpoint.
    The packed env cannot import pyannote.audio (einops and other dependencies are missing), so only the three source
    files the ResNet needs are loaded from the pyannote fork, with torch's functorch.einops for `rearrange`. The fbank
    settings are WeSpeakerResNet34's defaults, copied from that fork's models/embedding/wespeaker/__init__.py."""
    from functools import partial
    import functorch.einops
    import torchaudio.compliance.kaldi as kaldi
    from models.wespeaker_teacher import WeSpeakerTeacher

    def load(name, rel):
        for i in range(1, name.count(".") + 1):                 # empty parent packages, so `from a.b import c` resolves
            sys.modules.setdefault(name.rsplit(".", i)[0], types.ModuleType(name.rsplit(".", i)[0]))
        spec = importlib.util.spec_from_file_location(name, f"{PYANNOTE_CODE}/pyannote/audio/{rel}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod

    sys.modules.setdefault("einops", functorch.einops)
    load("pyannote.audio.models.blocks.pooling", "models/blocks/pooling.py")
    load("pyannote.audio.utils.receptive_field", "utils/receptive_field.py")
    resnet = load("pyannote_wespeaker_resnet", "models/embedding/wespeaker/resnet.py")

    class WeSpeakerResNet34(torch.nn.Module):
        dimension = 256

        def __init__(self):
            super().__init__()
            self.resnet = resnet.ResNet34(80, 256, pooling_func="TSTP", two_emb_layer=False)
            self._fbank = partial(kaldi.fbank, num_mel_bins=80, frame_length=25.0, round_to_power_of_two=True,
                                  frame_shift=10.0, snip_edges=True, dither=0.0, sample_frequency=16000,
                                  window_type="hamming", use_energy=False)

        def compute_fbank(self, waveforms):                     # (batch, channel, samples) -> (batch, frames, mels)
            features = torch.vmap(self._fbank)(waveforms * (1 << 15))
            return features - torch.mean(features, dim=1, keepdim=True)

    teacher = WeSpeakerTeacher.__new__(WeSpeakerTeacher)
    torch.nn.Module.__init__(teacher)
    teacher.model = WeSpeakerResNet34()
    prefix = "single_sp_model.model."
    teacher.model.load_state_dict({k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}, strict=True)
    teacher.emb_dim, teacher.min_samples = teacher.model.dimension, 1600
    teacher.requires_grad_(False)
    return teacher.eval()


class SpkCountTSE(E2EpSE):
    """E2EpSE with targets restricted to speakers who are present (label >= 0)."""

    def embed(self, target):
        if isinstance(self.single_sp_model, torch.nn.Module) and type(self.single_sp_model).__name__ == "WeSpeakerTeacher":
            return self.single_sp_model(target)                 # strips digital silence per item itself
        return embed_trimmed(self.single_sp_model, target)

    def extract(self, mix, source, which):
        """which [B]: target source per example -> estimate, target (same length)."""
        target = source[torch.arange(len(source), device=source.device), which]
        out, _ = self(mix, emb=self.embed(target))
        L = min(out.shape[-1], target.shape[-1])
        return out[..., :L], target[..., :L]

    def training_step(self, batch, batch_idx):
        mix, source, labels = batch
        present = (labels >= 0).float()
        assert (present.sum(1) >= 1).all()
        out, target = self.extract(mix, source, torch.multinomial(present, 1).squeeze(1))
        loss = self.loss(out, target)
        self.log("train/SI-SDR_loss", loss, on_step=True, on_epoch=True, prog_bar=True, batch_size=len(mix))
        return loss

    def on_validation_epoch_start(self):
        self.scores = {"2spk": [], "1spk": []}

    def validation_step(self, batch, batch_idx, dataloader_idx=0):
        mix, source, labels = batch
        for k in range(2):
            here = labels[:, k] >= 0
            if not here.any():
                continue
            m, s = mix[here], source[here]
            out, target = self.extract(m, s, torch.full((len(m),), k, device=m.device))
            m = m[..., :target.shape[-1]]
            noisy = (m - s.sum(1)[..., :m.shape[-1]]).abs().amax(1) > 1e-4
            self.scores[("2spk", "1spk")[dataloader_idx]].append(
                torch.stack([si_sdr(out, target), si_sdr(m, target), noisy.float()], 1).cpu())

    def on_validation_epoch_end(self):
        res = {}
        if not all(self.scores.values()):        # one dataloader only (smoke test): skip the epoch score
            return
        for c, v in self.scores.items():
            if not v:
                continue
            est, inp, noisy = torch.cat(v).unbind(1)
            n = noisy > 0
            res[f"val/{c}_SI-SDR"] = est.mean()
            if c == "2spk":
                res["val/2spk_SI-SDRi"] = (est - inp).mean()
            else:       # without noise a 1-speaker input already equals its target, so SI-SDRi only makes sense with noise
                res["val/1spk_noisy_SI-SDRi"], res["val/1spk_clean_SI-SDR"] = (est - inp)[n].mean(), est[~n].mean()
        if self.scores["1spk"] and self.scores["2spk"]:     # the score that picks the final epoch (user decision, 2026-12-21)
            res["val/select_SI-SDRi"] = (res["val/1spk_noisy_SI-SDRi"] + res["val/2spk_SI-SDRi"]) / 2
        self.log_dict(res)
        print(f"[val] epoch {self.current_epoch} | " + " | ".join(f"{k[4:]} {float(x):.2f}" for k, x in res.items()), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--teacher", choices=list(TEACHERS), default="wavlm")
    p.add_argument("--max_epochs", type=int, default=10)
    p.add_argument("--patience", type=int, default=3, help="early stop: epochs without a better val/select_SI-SDRi")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--accumulate", type=int, default=4)
    p.add_argument("--num_workers", type=int, default=16)
    p.add_argument("--ckpt_dir", default="", help="default: model_ckpts/<run name of --teacher>")
    p.add_argument("--smoke", type=int, default=0, help="N train and N val batches, no wandb")
    a = p.parse_args()
    pl.seed_everything(42, workers=True)

    INIT_CKPT, RUN = TEACHERS[a.teacher]
    a.ckpt_dir = a.ckpt_dir or f"{BACKUP}/model_ckpts/{RUN}"
    model = SpkCountTSE(lr=1e-4)
    state = torch.load(INIT_CKPT, map_location="cpu", weights_only=False)["state_dict"]
    if a.teacher == "wespeaker":
        model.single_sp_model = wespeaker_from_ckpt(state)      # replaces the WavLM teacher E2EpSE builds
        # same embedder as the main table's WeSpeaker rows: compare with its stored clean-source embeddings
        z = np.load(OVL_V2)
        ds = D.MyLibri2Mix(f"{META}/mixture_test_mix_clean.csv", f"{META}/train360_mapping.json", split="test",
                           add_online_noise=False)
        with torch.no_grad():
            cos = [float(model.single_sp_model(ds[i][1][k][None])[0] @ torch.from_numpy(z["emb__wespeaker_clean"][i, k]))
                   for i in range(8) for k in range(2)]
        print(f"[wespeaker] cosine to the stored WeSpeaker embeddings of 8 test mixtures: min {min(cos):.4f}, mean {np.mean(cos):.4f}")
        assert min(cos) > 0.99, "WeSpeaker built from the checkpoint does not reproduce the main table's embeddings"
    teacher = {k: v for k, v in state.items() if k.startswith("single_sp_model.")}
    own = model.state_dict()
    assert teacher and teacher.keys() == {k for k in own if k.startswith("single_sp_model.")} \
        and all(torch.equal(v, own[k]) for k, v in teacher.items()), "INIT_CKPT was trained with another teacher"
    model.load_state_dict(state, strict=True)
    print(f"[init] {INIT_CKPT} | teacher {a.teacher} | P(1 speaker) {P_ONE:.3f} | batch {a.batch_size} x {a.accumulate}"
          f" | early stop after {a.patience} epochs without a better val/select_SI-SDRi")

    os.makedirs(a.ckpt_dir, exist_ok=True)
    logger = False if a.smoke else WandbLogger(project=RUN, name=RUN, log_model=False, save_dir=f"{a.ckpt_dir}/wandb_logs")
    trainer = pl.Trainer(
        strategy="auto", accelerator="gpu", devices=1,        # NCCL is broken on csegpu1 since Dec 6
        max_epochs=a.max_epochs, accumulate_grad_batches=a.accumulate, gradient_clip_val=5.0,
        logger=logger, enable_progress_bar=False, num_sanity_val_steps=0,
        limit_train_batches=a.smoke or 1.0, limit_val_batches=a.smoke * 16 or 1.0,
        callbacks=[pl.callbacks.ModelCheckpoint(dirpath=a.ckpt_dir, filename="{epoch}", save_top_k=-1, save_last=True,
                                                save_on_train_epoch_end=True),
                   pl.callbacks.EarlyStopping(monitor="val/select_SI-SDRi", mode="max", patience=a.patience,
                                              check_on_train_epoch_end=False, verbose=True),
                   Progress(every_n_steps=a.smoke or 200)])
    dm = DataModule(a.batch_size, a.num_workers)
    last = os.path.join(a.ckpt_dir, "last.ckpt")
    if os.path.exists(last):
        print(f"[resume] {last}")
        trainer.fit(model, datamodule=dm, ckpt_path=last)
    else:
        print("[baseline] the original extractor on the same validation inputs:")
        trainer.validate(model, datamodule=dm, verbose=False)
        trainer.fit(model, datamodule=dm)
    print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")
