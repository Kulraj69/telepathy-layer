"""Two front ends for the same EEG epochs: band power, and CSP."""
from __future__ import annotations

import numpy as np
from scipy.signal import welch

SFREQ = 160.0
BANDS = ((8.0, 13.0), (13.0, 30.0))  # mu, beta
# Filter bank for the Riemannian decoder: five 4 Hz bands covering 8-30 Hz.
FB_BANDS = ((8.0, 12.0), (12.0, 16.0), (16.0, 20.0), (20.0, 24.0), (24.0, 30.0))
CSP_COMPONENTS = 4


def bandpass(X: np.ndarray, sfreq: float = SFREQ, lo: float = 8.0, hi: float = 30.0) -> np.ndarray:
    """Zero-phase 8-30 Hz filter along the time axis of (trials, channels, times)."""
    import mne

    out = np.empty_like(X)
    for i in range(X.shape[0]):
        out[i] = mne.filter.filter_data(
            X[i], sfreq, lo, hi, method="fir", verbose="error"
        )
    return out


def bandpower_features(X: np.ndarray, sfreq: float, bands=BANDS) -> np.ndarray:
    """Log band power per channel per band -> (trials, channels*bands)."""
    freqs, psd = welch(X, fs=sfreq, nperseg=min(256, X.shape[-1]), axis=-1)
    feats = []
    for lo, hi in bands:
        idx = (freqs >= lo) & (freqs < hi)
        feats.append(np.log(psd[..., idx].mean(axis=-1) + 1e-30))
    return np.concatenate(feats, axis=1)


def fit_csp(X_filt: np.ndarray, y: np.ndarray):
    """Fit CSP on labelled filtered epochs."""
    from mne.decoding import CSP

    csp = CSP(n_components=CSP_COMPONENTS, reg=None, log=True, norm_trace=False)
    csp.fit(X_filt, y)
    return csp
