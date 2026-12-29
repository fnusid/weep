"""Frozen WeSpeaker ResNet34 teacher (pyannote/wespeaker-voxceleb-resnet34-LM, the embedder of
pyannote/speaker-diarization-3.1, trained on VoxCeleb).

Drop-in for the WavLM / ECAPA single-speaker teachers:
    teacher = WeSpeakerTeacher()
    emb = teacher(source)      # source [B, T] (or [B, 1, T]) -> [B, 256], L2-normalised

Digital silence is removed before embedding. WeSpeaker mean-normalises its fbank features over the
whole input, so exact zeros (batch padding, the stretch before / after a speaker talks in the
overlap datasets) shift that mean and wreck the embedding: on Libri2Mix_ovl50to80 sources the
cosine to the speech-only embedding is 0.57 as stored and 0.27 with 2 s of batch padding.
"""
import inspect
import os
import sysconfig
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F

WESPEAKER = "pyannote/wespeaker-voxceleb-resnet34-LM"


def pyannote_compat():
    """mtse env quirks for the editable pyannote-audio 3.3.2 fork:
    - its regular pyannote/__init__.py shadows site-packages/pyannote/{core,database,...};
    - it passes use_auth_token= to hf_hub_download, which huggingface_hub>=1.0 rejects;
    - torch>=2.6 defaults torch.load to weights_only=True, which can't unpickle pyannote ckpts."""
    import pyannote

    site = os.path.join(sysconfig.get_paths()["purelib"], "pyannote")
    if os.path.isdir(site) and site not in list(pyannote.__path__):
        pyannote.__path__.append(site)
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

    import huggingface_hub

    if "use_auth_token" in inspect.signature(huggingface_hub.hf_hub_download).parameters:
        return

    def hf_hub_download(*a, use_auth_token=None, **kw):
        if use_auth_token is not None:
            kw.setdefault("token", use_auth_token)
        return huggingface_hub.hf_hub_download(*a, **kw)

    import pyannote.audio.core.model
    import pyannote.audio.core.pipeline
    import pyannote.audio.pipelines.speaker_verification

    for mod in (pyannote.audio.core.model, pyannote.audio.core.pipeline,
                pyannote.audio.pipelines.speaker_verification):
        mod.hf_hub_download = hf_hub_download


class WeSpeakerTeacher(nn.Module):
    def __init__(self, name: str = WESPEAKER, min_samples: int = 1600):
        """min_samples: sources with less non-silent audio than this (0.1 s) get a zero embedding."""
        super().__init__()
        pyannote_compat()
        from pyannote.audio import Model

        self.model = Model.from_pretrained(name)
        if self.model is None:  # pyannote swallows download errors and returns None
            raise RuntimeError(f"Could not load {name} from the Hugging Face hub")
        self.emb_dim = self.model.dimension
        self.min_samples = min_samples
        self.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True):
        return super().train(False)  # frozen: BatchNorm must stay in eval mode

    @torch.no_grad()
    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        if audio.dim() == 3:  # [B, 1, T]
            audio = audio.squeeze(1)
        out = audio.new_zeros(audio.shape[0], self.emb_dim)
        keep, feats = [], []
        for i, x in enumerate(audio):
            nz = torch.nonzero(x).flatten()
            if len(nz) == 0 or nz[-1] - nz[0] + 1 < self.min_samples:
                continue
            # fbank is mean-normalised per item, over the non-silent extent only
            feats.append(self.model.compute_fbank(x[None, None, nz[0]: nz[-1] + 1])[0])
            keep.append(i)
        if not keep:
            return out
        n = torch.tensor([len(f) for f in feats], device=audio.device)
        fbank = nn.utils.rnn.pad_sequence(feats, batch_first=True)  # zero = the per-item mean after centring
        weights = (torch.arange(fbank.shape[1], device=audio.device)[None] < n[:, None]).float()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # pooling warns that weights are resampled to its frame rate
            emb = self.model.resnet(fbank, weights=weights)[1]  # padded frames get zero pooling weight
        out[keep] = F.normalize(emb, p=2, dim=-1).to(out.dtype)
        return out
