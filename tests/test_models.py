"""Pipeline mechanics on synthetic data, so these run without the dataset."""
import numpy as np

from telepathy.models import BandpowerLDA, TangentLDA


def make_epochs(n=60, ch=17, t=481, seed=0):
    """Two classes with different spatial covariance: class 1 is louder on the left half."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, ch, t))
    y = np.array([0, 1] * (n // 2))
    scale = np.ones((n, ch, 1))
    scale[y == 1, : ch // 2, :] = 2.5
    return (X * scale).astype(np.float32), y


def test_tangent_decoder_separates_synthetic_classes():
    X, y = make_epochs()
    model = TangentLDA().fit(X[:40], y[:40])
    acc = (model.predict(X[40:]) == y[40:]).mean()
    assert acc > 0.9, acc


def test_bandpower_decoder_separates_synthetic_classes():
    X, y = make_epochs()
    model = BandpowerLDA().fit(X[:40], y[:40], sfreq=160.0)
    acc = (model.predict(X[40:]) == y[40:]).mean()
    assert acc > 0.9, acc


def test_exported_weights_are_well_formed():
    X, y = make_epochs()
    exported = TangentLDA().fit(X[:40], y[:40]).to_dict()
    assert exported["name"] == "tangent-lda"
    assert len(exported["references"]) == len(exported["bands"]) == 5
    assert len(exported["coef"][0]) == len(exported["scaler_mean"]) == 5 * 17 * 18 // 2
    assert len(exported["intercept"]) == 1
