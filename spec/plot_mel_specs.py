#!/usr/bin/env python3
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torchaudio


SPEC_DIR = Path(__file__).resolve().parent


def load_audio(path: Path, target_sr: int) -> torch.Tensor:
    waveform, sample_rate = torchaudio.load(path)
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if sample_rate != target_sr:
        waveform = torchaudio.functional.resample(waveform, sample_rate, target_sr)
    return waveform


def to_log_mel(
    waveform: torch.Tensor,
    sample_rate: int,
    n_fft: int,
    hop_length: int,
    n_mels: int,
    f_min: float,
) -> torch.Tensor:
    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=sample_rate,
        n_fft=n_fft,
        win_length=n_fft,
        hop_length=hop_length,
        f_min=f_min,
        n_mels=n_mels,
        window_fn=torch.hamming_window,
        power=2.0,
    )
    mel = mel_transform(waveform).squeeze(0)
    return torch.log10(mel.clamp_min(1e-10))


def main() -> None:
    sample_rate = 16000
    n_fft = 512
    hop_length = 128
    n_mels = 80
    f_min = 20.0

    items = [
        ("Mix", SPEC_DIR / "mix.wav"),
        ("Pred 0", SPEC_DIR / "pred_0.wav"),
        ("Target 0", SPEC_DIR / "tgt_0.wav"),
        ("Pred 1", SPEC_DIR / "pred_1.wav"),
        ("Target 1", SPEC_DIR / "tgt_1.wav"),
    ]

    fig, axes = plt.subplots(len(items), 1, figsize=(14, 12), sharex=True)
    image = None

    for ax, (title, wav_path) in zip(axes, items):
        waveform = load_audio(wav_path, sample_rate)
        log_mel = to_log_mel(
            waveform,
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels,
            f_min=f_min,
        )
        duration = waveform.shape[-1] / sample_rate
        image = ax.imshow(
            log_mel.numpy(),
            origin="lower",
            aspect="auto",
            interpolation="nearest",
            extent=[0.0, duration, 0, n_mels],
        )
        ax.set_title(title)
        ax.set_ylabel("Mel bin")

    axes[-1].set_xlabel("Time (s)")
    fig.suptitle("Mel Spectrogram Comparison", fontsize=16)
    fig.tight_layout(rect=[0, 0, 0.94, 0.97])
    if image is not None:
        colorbar = fig.colorbar(image, ax=axes, pad=0.01)
        colorbar.set_label("log10 power")

    output_path = SPEC_DIR / "mel_spectrograms.png"
    fig.savefig(output_path, dpi=200)
    print(f"Saved mel spectrogram figure to {output_path}")
    plt.show()


if __name__ == "__main__":
    main()
