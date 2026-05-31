from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from amc.data import load_radioml_2016_pickle, load_radioml_2018_h5
from amc.spectrogram import build_spectrograms
from amc.visualize import plot_constellation, plot_fft, plot_spectrogram, plot_waveform


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate Week 1 AMC signal visualizations")
    p.add_argument("--dataset-format", choices=["radioml2016", "radioml2018"], required=True)
    p.add_argument("--dataset-path", required=True)
    p.add_argument("--sample-index", type=int, default=0)
    p.add_argument("--output-dir", type=str, default="outputs/figures")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    dataset_path = Path(args.dataset_path)
    output_dir = Path(args.output_dir)

    if args.dataset_format == "radioml2016":
        x, y, classes = load_radioml_2016_pickle(dataset_path)
    else:
        x, y, classes = load_radioml_2018_h5(dataset_path)

    idx = max(0, min(args.sample_index, len(x) - 1))
    label = classes[y[idx]]
    sample_iq = x[idx]
    sample_spec = build_spectrograms(x[idx : idx + 1])[0, 0]

    prefix = f"sample_{idx}_{label.replace('/', '_')}"
    plot_waveform(sample_iq, output_dir / f"{prefix}_waveform.png", f"Waveform ({label})")
    plot_fft(sample_iq, output_dir / f"{prefix}_fft.png", f"FFT Spectrum ({label})")
    plot_constellation(
        sample_iq,
        output_dir / f"{prefix}_constellation.png",
        f"Constellation ({label})",
    )
    plot_spectrogram(
        sample_spec,
        output_dir / f"{prefix}_spectrogram.png",
        f"Spectrogram ({label})",
    )

    print(f"Saved visualizations to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()

