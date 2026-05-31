from __future__ import annotations

import argparse
import pickle
from pathlib import Path
from typing import Dict, Tuple

import numpy as np


KEY = Tuple[str, int]


def _awgn(signal: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    signal_power = np.mean(np.abs(signal) ** 2)
    snr_linear = 10 ** (snr_db / 10.0)
    noise_power = signal_power / max(snr_linear, 1e-8)
    noise_std = np.sqrt(noise_power / 2.0)
    noise = noise_std * (rng.normal(size=signal.shape) + 1j * rng.normal(size=signal.shape))
    return signal + noise


def _normalize_complex(x: np.ndarray) -> np.ndarray:
    return x / (np.sqrt(np.mean(np.abs(x) ** 2)) + 1e-8)


def _make_bpsk(n: int, length: int, rng: np.random.Generator) -> np.ndarray:
    out = np.zeros((n, length), dtype=np.complex64)
    sps = 4
    n_syms = int(np.ceil(length / sps))
    for i in range(n):
        bits = rng.integers(0, 2, size=n_syms)
        syms = (2 * bits - 1).astype(np.float32)
        sig = np.repeat(syms, sps)[:length].astype(np.complex64)
        out[i] = _normalize_complex(sig)
    return out


def _make_qpsk(n: int, length: int, rng: np.random.Generator) -> np.ndarray:
    out = np.zeros((n, length), dtype=np.complex64)
    sps = 4
    n_syms = int(np.ceil(length / sps))
    const = np.array([1 + 1j, 1 - 1j, -1 + 1j, -1 - 1j], dtype=np.complex64) / np.sqrt(2)
    for i in range(n):
        idx = rng.integers(0, 4, size=n_syms)
        syms = const[idx]
        sig = np.repeat(syms, sps)[:length]
        out[i] = _normalize_complex(sig)
    return out


def _make_16qam(n: int, length: int, rng: np.random.Generator) -> np.ndarray:
    out = np.zeros((n, length), dtype=np.complex64)
    sps = 4
    n_syms = int(np.ceil(length / sps))
    levels = np.array([-3, -1, 1, 3], dtype=np.float32)
    for i in range(n):
        i_idx = rng.integers(0, 4, size=n_syms)
        q_idx = rng.integers(0, 4, size=n_syms)
        syms = (levels[i_idx] + 1j * levels[q_idx]) / np.sqrt(10)
        sig = np.repeat(syms, sps)[:length].astype(np.complex64)
        out[i] = _normalize_complex(sig)
    return out


def _make_ofdm(n: int, length: int, rng: np.random.Generator) -> np.ndarray:
    out = np.zeros((n, length), dtype=np.complex64)
    n_sc = 64
    cp = 16
    block_len = n_sc + cp
    qpsk_const = np.array([1 + 1j, 1 - 1j, -1 + 1j, -1 - 1j], dtype=np.complex64) / np.sqrt(2)

    for i in range(n):
        sig = np.zeros(length, dtype=np.complex64)
        pos = 0
        while pos < length:
            data = qpsk_const[rng.integers(0, 4, size=n_sc)]
            ofdm_sym = np.fft.ifft(data, n=n_sc).astype(np.complex64)
            with_cp = np.concatenate([ofdm_sym[-cp:], ofdm_sym])
            chunk = with_cp[: min(block_len, length - pos)]
            sig[pos : pos + len(chunk)] = chunk
            pos += len(chunk)
        out[i] = _normalize_complex(sig)
    return out


def to_radioml_dict(
    samples_per_class_per_snr: int,
    sample_len: int,
    snrs: list[int],
    seed: int,
) -> Dict[KEY, np.ndarray]:
    rng = np.random.default_rng(seed)
    generators = {
        "BPSK": _make_bpsk,
        "QPSK": _make_qpsk,
        "16QAM": _make_16qam,
        "OFDM": _make_ofdm,
    }

    data: Dict[KEY, np.ndarray] = {}
    for mod_name, mod_fn in generators.items():
        clean = mod_fn(samples_per_class_per_snr * len(snrs), sample_len, rng)
        for j, snr in enumerate(snrs):
            start = j * samples_per_class_per_snr
            end = (j + 1) * samples_per_class_per_snr
            block = clean[start:end]
            noisy = np.stack([_awgn(x, snr, rng) for x in block], axis=0)
            iq = np.stack([noisy.real, noisy.imag], axis=-1).astype(np.float32)  # [N,T,2]
            data[(mod_name, int(snr))] = iq
    return data


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate synthetic RadioML-style AMC dataset")
    p.add_argument("--output-path", default="data/raw/RML2016.10a_dict.pkl")
    p.add_argument("--samples-per-class-per-snr", type=int, default=200)
    p.add_argument("--sample-len", type=int, default=128)
    p.add_argument("--snrs", type=int, nargs="+", default=[-10, -5, 0, 5, 10, 15, 20])
    p.add_argument("--seed", type=int, default=123)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_path = Path(args.output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    data = to_radioml_dict(
        samples_per_class_per_snr=args.samples_per_class_per_snr,
        sample_len=args.sample_len,
        snrs=args.snrs,
        seed=args.seed,
    )
    with out_path.open("wb") as f:
        pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)

    total = sum(v.shape[0] for v in data.values())
    print(f"Saved synthetic dataset to: {out_path.resolve()}")
    print(f"Total examples: {total}")
    print("Classes: BPSK, QPSK, 16QAM, OFDM")
    print(f"SNRs: {args.snrs}")


if __name__ == "__main__":
    main()

