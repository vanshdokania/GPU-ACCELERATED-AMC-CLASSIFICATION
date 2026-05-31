from __future__ import annotations

import numpy as np
from scipy.signal import stft


def iq_to_complex(x_iq: np.ndarray) -> np.ndarray:
    # x_iq shape: [N, 2, T]
    return x_iq[:, 0, :] + 1j * x_iq[:, 1, :]


def build_spectrograms(
    x_iq: np.ndarray,
    nperseg: int = 64,
    noverlap: int = 32,
) -> np.ndarray:
    complex_sig = iq_to_complex(x_iq)
    specs = []
    for sample in complex_sig:
        _, _, zxx = stft(
            sample,
            nperseg=nperseg,
            noverlap=noverlap,
            padded=False,
            boundary=None,
        )
        mag = np.abs(zxx)
        log_mag = np.log1p(mag)
        specs.append(log_mag.astype(np.float32))
    spec = np.stack(specs, axis=0)  # [N, F, T]

    # Add channel dim for CNN: [N, 1, F, T]
    spec = np.expand_dims(spec, axis=1)
    return spec

