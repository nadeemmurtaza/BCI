"""
Advanced Motor Imagery BCI Decoders (Leakage-Free scikit-learn Estimators)
--------------------------------------------------------------------------
Implements three complementary state-of-the-art EEG decoding paradigms:
  1. Classical CSP + Shrinkage LDA (8-30 Hz sensorimotor band)
  2. Filter Bank CSP (FBCSP) + Mutual Information Selection + Shrinkage LDA
  3. Riemannian Geometry Tangent Space Projection (SPD Covariance Manifold) + L2 Logistic Regression

All spatial filters, covariance means, and feature selectors are fitted strictly
inside cross-validation training folds to prevent data leakage.
"""

from __future__ import annotations

from functools import partial
from typing import List, Tuple

import numpy as np
from scipy.linalg import eigh
from scipy.signal import butter, sosfiltfilt
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def _regularized_covariance(trial: np.ndarray, reg: float = 0.05) -> np.ndarray:
    """
    Compute trace-normalized, shrinkage-regularized spatial covariance matrix
    for a single EEG epoch of shape (n_channels, n_times).
    Guarantees Symmetric Positive Definite (SPD) conditioning.
    """
    centered = trial - np.mean(trial, axis=-1, keepdims=True)
    cov = centered @ centered.T
    trace = np.trace(cov)
    if trace > 0:
        cov = cov / trace
    n_ch = cov.shape[0]
    cov = (1.0 - reg) * cov + reg * (np.trace(cov) / n_ch) * np.eye(n_ch)
    return 0.5 * (cov + cov.T)


def _bandpass_epochs(
    X: np.ndarray,
    sfreq: float,
    l_freq: float,
    h_freq: float,
    order: int = 4,
) -> np.ndarray:
    """Zero-phase Butterworth bandpass filter across the time axis of (N, C, T)."""
    nyq = 0.5 * sfreq
    low = max(l_freq / nyq, 1e-4)
    high = min(h_freq / nyq, 0.999)
    sos = butter(order, [low, high], btype="bandpass", output="sos")
    return sosfiltfilt(sos, X, axis=-1)


class BandpassTransformer(BaseEstimator, TransformerMixin):
    """scikit-learn wrapper for zero-phase temporal bandpass filtering."""

    def __init__(self, sfreq: float = 160.0, l_freq: float = 8.0, h_freq: float = 30.0, order: int = 4):
        self.sfreq = sfreq
        self.l_freq = l_freq
        self.h_freq = h_freq
        self.order = order

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return _bandpass_epochs(X, self.sfreq, self.l_freq, self.h_freq, self.order)


class SpatialCSP(BaseEstimator, TransformerMixin):
    """
    Regularized Common Spatial Patterns (CSP) for binary motor imagery decoding.
    Learns spatial filters maximizing variance for one class while minimizing it
    for the other, and outputs log-normalized band-power variance features.
    """

    def __init__(self, n_components: int = 6, reg: float = 0.05):
        self.n_components = n_components
        self.reg = reg

    def fit(self, X: np.ndarray, y: np.ndarray):
        classes = np.unique(y)
        if len(classes) != 2:
            raise ValueError(f"SpatialCSP supports binary classification; got classes {classes}.")

        cov_0 = np.mean([_regularized_covariance(trial, self.reg) for trial in X[y == classes[0]]], axis=0)
        cov_1 = np.mean([_regularized_covariance(trial, self.reg) for trial in X[y == classes[1]]], axis=0)
        composite = cov_0 + cov_1

        # Generalized eigenvalue decomposition: cov_0 * w = lambda * (cov_0 + cov_1) * w
        eigvals, eigvecs = eigh(cov_0, composite)
        order = np.argsort(eigvals)[::-1]
        eigvecs = eigvecs[:, order]

        # Select extreme spatial filters from both ends of the eigenspectrum
        n_comp = min(self.n_components, eigvecs.shape[1])
        half = n_comp // 2
        idx = list(range(half)) + list(range(eigvecs.shape[1] - (n_comp - half), eigvecs.shape[1]))

        self.filters_ = eigvecs[:, idx].T  # shape: (n_comp, n_channels)
        # Forward spatial patterns A = (W^-1)^T; row k of pinv(eigvecs) matches row k of filters_
        self.patterns_ = np.linalg.pinv(eigvecs)[idx]
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        n_trials = X.shape[0]
        feats = np.zeros((n_trials, self.filters_.shape[0]), dtype=np.float64)
        for i in range(n_trials):
            proj = self.filters_ @ X[i]
            var = np.var(proj, axis=-1)
            var = np.maximum(var, 1e-12)
            feats[i] = np.log(var / np.sum(var))
        return feats


class FilterBankCSP(BaseEstimator, TransformerMixin):
    """
    Filter Bank Common Spatial Patterns (FBCSP, Ang et al., 2008).
    Decomposes multi-channel EEG into overlapping frequency sub-bands covering
    Theta, Mu, and Beta rhythms, fits a dedicated CSP per band on training folds,
    and concatenates all log-variance spatial features for downstream selection.
    """

    DEFAULT_BANDS: Tuple[Tuple[float, float], ...] = (
        (4.0, 8.0),
        (8.0, 12.0),
        (12.0, 16.0),
        (16.0, 20.0),
        (20.0, 24.0),
        (24.0, 28.0),
        (28.0, 32.0),
    )

    def __init__(
        self,
        sfreq: float = 160.0,
        bands: Tuple[Tuple[float, float], ...] | None = None,
        n_components_per_band: int = 4,
        reg: float = 0.05,
    ):
        self.sfreq = sfreq
        self.bands = bands
        self.n_components_per_band = n_components_per_band
        self.reg = reg

    def _get_bands(self) -> Tuple[Tuple[float, float], ...]:
        return self.bands if self.bands is not None else self.DEFAULT_BANDS

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.csps_: List[SpatialCSP] = []
        for low, high in self._get_bands():
            X_band = _bandpass_epochs(X, self.sfreq, low, high)
            csp = SpatialCSP(n_components=self.n_components_per_band, reg=self.reg)
            csp.fit(X_band, y)
            self.csps_.append(csp)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        band_feats = []
        for (low, high), csp in zip(self._get_bands(), self.csps_):
            X_band = _bandpass_epochs(X, self.sfreq, low, high)
            band_feats.append(csp.transform(X_band))
        return np.hstack(band_feats)


class RiemannianTangentSpace(BaseEstimator, TransformerMixin):
    """
    Riemannian Geometry Tangent Space Mapping for SPD EEG Covariance Matrices
    (Barachant et al., 2012).

    1. Estimates regularized SPD spatial covariances C_i for each trial.
    2. Computes the Log-Euclidean Riemannian mean C_ref on the training set.
    3. Projects every trial covariance onto the tangent space at C_ref:
           S_i = log(C_ref^{-1/2} @ C_i @ C_ref^{-1/2})
    4. Vectorizes the upper triangle with sqrt(2) weighting on off-diagonals
       to preserve the Frobenius norm.
    """

    def __init__(self, reg: float = 0.1):
        self.reg = reg

    @staticmethod
    def _spd_func(mat: np.ndarray, fn) -> np.ndarray:
        vals, vecs = eigh(mat)
        vals = np.maximum(vals, 1e-10)
        return (vecs * fn(vals)) @ vecs.T

    def fit(self, X: np.ndarray, y=None):
        covs = [_regularized_covariance(trial, self.reg) for trial in X]
        # Log-Euclidean Frechet mean on the SPD manifold
        log_mean = np.mean([self._spd_func(c, np.log) for c in covs], axis=0)
        self.ref_mean_ = self._spd_func(log_mean, np.exp)
        self.inv_sqrt_ref_ = self._spd_func(self.ref_mean_, lambda v: 1.0 / np.sqrt(v))
        n_ch = X.shape[1]
        self._triu_idx = np.triu_indices(n_ch)
        self._weights = np.where(self._triu_idx[0] == self._triu_idx[1], 1.0, np.sqrt(2.0))
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        n_trials = X.shape[0]
        n_feats = len(self._triu_idx[0])
        out = np.zeros((n_trials, n_feats), dtype=np.float64)

        for i in range(n_trials):
            cov = _regularized_covariance(X[i], self.reg)
            whitened = self.inv_sqrt_ref_ @ cov @ self.inv_sqrt_ref_
            whitened = 0.5 * (whitened + whitened.T)
            tangent = self._spd_func(whitened, np.log)
            out[i] = tangent[self._triu_idx] * self._weights
        return out


def build_decoder_pipelines(sfreq: float = 160.0, n_channels: int = 64) -> dict[str, Pipeline]:
    """Return the three benchmarked Motor Imagery BCI decoding pipelines."""
    n_csp = min(6, max(2, n_channels // 2 * 2))
    n_fbcsp_band = min(4, max(2, n_channels // 2 * 2))
    k_mi = min(12, n_fbcsp_band * len(FilterBankCSP.DEFAULT_BANDS))

    return {
        "CSP + Shrinkage LDA": Pipeline([
            ("bandpass", BandpassTransformer(sfreq=sfreq, l_freq=8.0, h_freq=30.0)),
            ("csp", SpatialCSP(n_components=n_csp, reg=0.05)),
            ("clf", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
        ]),
        "FBCSP + MI + Shrinkage LDA": Pipeline([
            ("fbcsp", FilterBankCSP(sfreq=sfreq, n_components_per_band=n_fbcsp_band, reg=0.05)),
            ("mi_select", SelectKBest(score_func=partial(mutual_info_classif, random_state=42), k=k_mi)),
            ("scaler", StandardScaler()),
            ("clf", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
        ]),
        "Riemannian Tangent Space + LR": Pipeline([
            ("bandpass", BandpassTransformer(sfreq=sfreq, l_freq=8.0, h_freq=30.0)),
            ("riemann", RiemannianTangentSpace(reg=0.1)),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=0.5, max_iter=1000, solver="lbfgs")),
        ]),
    }
