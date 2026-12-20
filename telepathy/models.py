"""Two decoders over the same epochs, both exportable to plain JSON."""
from __future__ import annotations

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler

from .features import BANDS, CSP_COMPONENTS, FB_BANDS, SFREQ, bandpass, bandpower_features, fit_csp


def _two_class_scores(w: np.ndarray, b: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Binary LDA gives one discriminant; turn it into two class scores.

    sklearn's convention: a positive score means class 1 (right hand). So the
    class-1 score is +z and class-0 is -z, which keeps softmax and argmax
    identical to sklearn's own predict/predict_proba for the binary case.
    """
    z = F @ w.reshape(-1, 1) + b.reshape(-1)
    z = z.reshape(len(F), -1)
    if z.shape[1] == 1:
        return np.hstack([-z, z])
    return z


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class BandpowerLDA:
    """Log mu/beta power per channel -> standardise -> shrinkage LDA.

    Every stage is linear or elementwise, so the whole decoder can be replayed
    exactly in another language. This is the decoder the web demo runs.
    """

    name = "bandpower-lda"

    def __init__(self):
        self.scaler = StandardScaler()
        self.lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
        self.sfreq = None

    def features(self, X):
        return bandpower_features(X, self.sfreq, BANDS)

    def fit_features(self, F, y):
        Fs = self.scaler.fit_transform(F)
        self.lda.fit(Fs, y)
        return self

    def fit(self, X, y, sfreq):
        self.sfreq = float(sfreq)
        return self.fit_features(self.features(X), y)

    def decision_features(self, F):
        Fs = self.scaler.transform(F)
        return _two_class_scores(self.lda.coef_, self.lda.intercept_, Fs)

    def decision(self, X):
        return self.decision_features(self.features(X))

    def predict_features(self, F):
        d = self.decision_features(F)
        return (d[:, 1] > d[:, 0]).astype(int)

    def predict(self, X):
        return self.predict_features(self.features(X))

    def predict_proba_features(self, F):
        return _softmax(self.decision_features(F))

    def predict_proba(self, X):
        return self.predict_proba_features(self.features(X))

    def to_dict(self):
        return {
            "name": self.name,
            "sfreq": self.sfreq,
            "bands": [list(b) for b in BANDS],
            "scaler_mean": self.scaler.mean_.tolist(),
            "scaler_scale": self.scaler.scale_.tolist(),
            "coef": self.lda.coef_.tolist(),
            "intercept": self.lda.intercept_.tolist(),
            "classes": [int(c) for c in self.lda.classes_],
        }


class CspLDA:
    """8-30 Hz -> CSP (4 components) -> log variance -> shrinkage LDA."""

    name = "csp-lda"

    def __init__(self):
        self.csp = None
        self.lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
        self.sfreq = None

    def fit(self, X, y, sfreq, X_filt=None):
        self.sfreq = float(sfreq)
        Xf = bandpass(X, self.sfreq) if X_filt is None else X_filt
        self.csp = fit_csp(Xf, y)
        return self.fit_features(self.csp.transform(Xf), y)

    def fit_features(self, F, y):
        self.lda.fit(F, y)
        return self

    def decision_from_features(self, F):
        return _two_class_scores(self.lda.coef_, self.lda.intercept_, F)

    def decision(self, X, X_filt=None):
        Xf = bandpass(X, self.sfreq) if X_filt is None else X_filt
        return self.decision_from_features(self.csp.transform(Xf))

    def predict(self, X, X_filt=None):
        d = self.decision(X, X_filt)
        return (d[:, 1] > d[:, 0]).astype(int)

    def predict_proba(self, X, X_filt=None):
        return _softmax(self.decision(X, X_filt))

    def to_dict(self):
        return {
            "name": self.name,
            "sfreq": self.sfreq,
            "n_components": CSP_COMPONENTS,
            "csp_filters": self.csp.filters_.tolist(),
            "coef": self.lda.coef_.tolist(),
            "intercept": self.lda.intercept_.tolist(),
            "classes": [int(c) for c in self.lda.classes_],
        }


class TangentLDA:
    """Riemannian geometry decoder: covariance -> tangent space -> shrinkage LDA.

    This is the primary decoder. Covariance matrices of the 8-30 Hz epochs live on
    the SPD manifold; mapping them to the tangent space at the training mean turns
    them into vectors that a linear classifier can use, and it does so without the
    channel-selection guesswork that plain CSP needs on 60-trial datasets.

    Every step is deterministic and exported in to_dict(), so the same decoder can
    be replayed in another language (the web demo does exactly that).
    """

    name = "tangent-lda"

    def __init__(self, bands=FB_BANDS, metric="riemann", estimator="scm"):
        self.bands = tuple(bands)
        self.metric = metric
        self.estimator = estimator
        self.ts = []
        self.scaler = None
        self.lda = None

    def _band_covs(self, X, lo, hi):
        from pyriemann.estimation import Covariances

        Xb = bandpass(np.asarray(X, dtype=np.float64), SFREQ, lo, hi)
        return Covariances(estimator=self.estimator).transform(Xb)

    def _features(self, X, fit=False):
        from pyriemann.tangentspace import TangentSpace

        feats = []
        if fit:
            self.ts = []
        for i, (lo, hi) in enumerate(self.bands):
            C = self._band_covs(X, lo, hi)
            if fit:
                self.ts.append(TangentSpace(metric=self.metric).fit(C))
            feats.append(self.ts[i].transform(C))
        return np.concatenate(feats, axis=1)

    def fit(self, X, y):
        F = self._features(X, fit=True)
        self.scaler = StandardScaler().fit(F)
        self.lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
        self.lda.fit(self.scaler.transform(F), y)
        return self

    def transform(self, X):
        return self.scaler.transform(self._features(X))

    def decision(self, X):
        return _two_class_scores(self.lda.coef_, self.lda.intercept_, self.transform(X))

    def predict(self, X):
        d = self.decision(X)
        return (d[:, 1] > d[:, 0]).astype(int)

    def predict_proba(self, X):
        return _softmax(self.decision(X))

    def to_dict(self):
        return {
            "name": self.name,
            "estimator": self.estimator,
            "metric": self.metric,
            "bands": [list(b) for b in self.bands],
            "references": [t.reference_.tolist() for t in self.ts],
            "scaler_mean": self.scaler.mean_.tolist(),
            "scaler_scale": self.scaler.scale_.tolist(),
            "coef": self.lda.coef_.tolist(),
            "intercept": self.lda.intercept_.tolist(),
            "classes": [int(c) for c in self.lda.classes_],
        }
