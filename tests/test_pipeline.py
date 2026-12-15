"""Unit tests for spatial filtering, Riemannian geometry, and leakage-free CV."""

from __future__ import annotations

import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.data_loader import generate_synthetic_mi_cohort
from src.decoders import FilterBankCSP, RiemannianTangentSpace, SpatialCSP, build_decoder_pipelines
from src.evaluation import (
    crop_time_window,
    evaluate_loso,
    evaluate_within_subject,
    sliding_window_decoding,
)


def test_decoders_shapes_and_accuracy():
    X, y, groups, times, sfreq = generate_synthetic_mi_cohort(
        n_subjects=3, n_trials_per_subject=30, n_channels=12, seed=7
    )
    X_act = crop_time_window(X, times, 0.5, 3.0)

    # Check CSP output shape and forward spatial patterns shape
    csp = SpatialCSP(n_components=4).fit(X_act, y)
    assert csp.transform(X_act).shape == (len(y), 4)
    assert csp.patterns_.shape == (4, 12)

    # Check FBCSP output shape (7 bands x 4 components = 28 features)
    fbcsp = FilterBankCSP(sfreq=sfreq, n_components_per_band=4).fit(X_act, y)
    assert fbcsp.transform(X_act).shape == (len(y), 28)

    # Check Riemannian Tangent Space vectorization: C*(C+1)/2 = 12*13/2 = 78
    riem = RiemannianTangentSpace(reg=0.1).fit(X_act, y)
    assert riem.transform(X_act).shape == (len(y), 78)

    # Verify leakage-free CV decodes well above chance
    pipes = build_decoder_pipelines(sfreq=sfreq, n_channels=12)
    within = evaluate_within_subject(pipes, X_act, y, groups, n_splits=3)
    loso = evaluate_loso(pipes, X_act, y, groups)
    for name in pipes:
        assert within[name]["mean_accuracy"] > 0.75, f"Low within-subject acc for {name}"
        assert loso[name]["mean_accuracy"] > 0.70, f"Low LOSO acc for {name}"

    # Verify sliding-window decoding returns aligned center/mean/std arrays
    centers, win_mean, win_std = sliding_window_decoding(
        pipes["CSP + Shrinkage LDA"], X, y, groups, times, win_len_s=1.0, step_s=0.5, n_splits=3
    )
    assert centers.shape == win_mean.shape == win_std.shape
    assert len(centers) > 0


if __name__ == "__main__":
    test_decoders_shapes_and_accuracy()
    print("All unit tests passed successfully!")
