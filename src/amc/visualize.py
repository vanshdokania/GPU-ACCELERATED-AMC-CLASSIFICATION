from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def plot_waveform(iq: np.ndarray, out_path: Path, title: str) -> None:
    ensure_parent(out_path)
    t = np.arange(iq.shape[-1])
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(t, iq[0], label="I", linewidth=1.2)
    ax.plot(t, iq[1], label="Q", linewidth=1.2)
    ax.set_title(title)
    ax.set_xlabel("Sample index")
    ax.set_ylabel("Amplitude")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_fft(iq: np.ndarray, out_path: Path, title: str) -> None:
    ensure_parent(out_path)
    x = iq[0] + 1j * iq[1]
    fft_vals = np.fft.fftshift(np.fft.fft(x))
    freqs = np.fft.fftshift(np.fft.fftfreq(len(x)))
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(freqs, 20 * np.log10(np.abs(fft_vals) + 1e-8))
    ax.set_title(title)
    ax.set_xlabel("Normalized frequency")
    ax.set_ylabel("Magnitude (dB)")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_constellation(iq: np.ndarray, out_path: Path, title: str) -> None:
    ensure_parent(out_path)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(iq[0], iq[1], s=8, alpha=0.65)
    ax.set_title(title)
    ax.set_xlabel("In-phase (I)")
    ax.set_ylabel("Quadrature (Q)")
    ax.grid(alpha=0.25)
    ax.set_aspect("equal", adjustable="box")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_spectrogram(spec: np.ndarray, out_path: Path, title: str) -> None:
    ensure_parent(out_path)
    fig, ax = plt.subplots(figsize=(8, 4))
    im = ax.imshow(spec, origin="lower", aspect="auto", cmap="magma")
    ax.set_title(title)
    ax.set_xlabel("Time frames")
    ax.set_ylabel("Frequency bins")
    fig.colorbar(im, ax=ax, label="log(1 + |STFT|)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)

