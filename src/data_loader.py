"""
PhysioNet EEGBCI Automated Data Loader & Clinical Preprocessor
--------------------------------------------------------------
Downloads and preprocesses real 64-channel BCI2000 Motor Imagery EEG
recordings from PhysioNet (https://physionet.org/files/eegmmidb/1.0.0/)
via MNE-Python.

Task paradigms supported:
  - left_right : Motor Imagery of Left Fist (T1) vs Right Fist (T2) -> runs [4, 8, 12]
  - hands_feet : Motor Imagery of Both Fists (T1) vs Both Feet (T2) -> runs [6, 10, 14]
"""

from __future__ import annotations

import warnings
from typing import Dict, List, Tuple

import numpy as np

# Known EEGBCI subjects with 128 Hz sampling rate or corrupted event annotations
KNOWN_ANOMALOUS_SUBJECTS = {88, 89, 92, 100, 104}

TASK_RUNS: Dict[str, List[int]] = {
    "left_right": [4, 8, 12],
    "hands_feet": [6, 10, 14],
}

TASK_LABELS: Dict[str, Tuple[str, str]] = {
    "left_right": ("Left Hand MI", "Right Hand MI"),
    "hands_feet": ("Both Hands MI", "Both Feet MI"),
}


def load_eegbci_subject(
    subject: int,
    task: str = "left_right",
    tmin: float = -1.0,
    tmax: float = 4.0,
    l_freq: float = 4.0,
    h_freq: float = 40.0,
    notch_freq: float = 60.0,
    apply_car: bool = True,
    data_path: str | None = None,
    verbose: str = "ERROR",
):
    """
    Download (if not cached) and preprocess real 64-channel EEGBCI EDF+ files
    for one subject.

    Returns
    -------
    epochs : mne.Epochs
        Preprocessed 64-channel epochs with standardized 10-05 scalp coordinates.
    X : np.ndarray, shape (n_epochs, n_channels, n_times)
        EEG epoch tensor in Volts (float64).
    y : np.ndarray, shape (n_epochs,)
        Binary labels: 0 = T1 (Left Hand / Both Hands), 1 = T2 (Right Hand / Both Feet).
    sfreq : float
        Sampling frequency in Hz (160.0 Hz for standard EEGBCI subjects).
    """
    import mne
    from mne.channels import make_standard_montage
    from mne.datasets import eegbci
    from mne.io import concatenate_raws, read_raw_edf

    if task not in TASK_RUNS:
        raise ValueError(f"Unknown task '{task}'. Choose from {list(TASK_RUNS.keys())}.")

    if subject in KNOWN_ANOMALOUS_SUBJECTS:
        warnings.warn(
            f"Subject {subject} is a known EEGBCI anomaly (non-standard sfreq/annotations). "
            "Results may differ or require resampling.",
            UserWarning,
        )

    mne.set_log_level(verbose)
    runs = TASK_RUNS[task]

    # Auto-fetch real .edf files from PhysioNet (cached under ~/mne_data)
    raw_fnames = eegbci.load_data(
        subjects=subject,
        runs=runs,
        path=data_path,
        update_path=False,
        verbose=verbose,
    )
    raws = [read_raw_edf(f, preload=True, verbose=verbose) for f in raw_fnames]
    raw = concatenate_raws(raws, verbose=verbose)

    # Standardize BCI2000 channel names (e.g., 'C3..' -> 'C3') and attach 3D scalp montage
    eegbci.standardize(raw)
    montage = make_standard_montage("standard_1005")
    raw.set_montage(montage, on_missing="ignore", verbose=verbose)

    # Resample to 160 Hz if an anomalous subject differs
    if not np.isclose(raw.info["sfreq"], 160.0):
        raw.resample(160.0, verbose=verbose)

    # 60 Hz notch filter (PhysioNet EEGBCI was recorded in the US at 60 Hz mains)
    if notch_freq is not None:
        raw.notch_filter(freqs=[notch_freq], verbose=verbose)

    # Zero-phase FIR bandpass covering Theta, Mu (8-12 Hz), and Beta (13-30 Hz) rhythms
    raw.filter(l_freq=l_freq, h_freq=h_freq, fir_design="firwin", verbose=verbose)

    # Common Average Reference (CAR) to suppress shared reference & volume-conduction noise
    if apply_car:
        raw.set_eeg_reference("average", projection=False, verbose=verbose)

    # Extract T1 and T2 motor imagery onset events (ignore T0 rest)
    events, event_id_all = mne.events_from_annotations(
        raw, event_id={"T1": 0, "T2": 1}, verbose=verbose
    )
    picks = mne.pick_types(raw.info, meg=False, eeg=True, exclude="bads")

    epochs = mne.Epochs(
        raw,
        events,
        event_id=event_id_all,
        tmin=tmin,
        tmax=tmax,
        picks=picks,
        baseline=None,  # Keep raw baseline for TFR & covariance stability
        preload=True,
        verbose=verbose,
    )

    X = epochs.get_data(copy=True).astype(np.float64)
    y = epochs.events[:, -1].astype(int)
    sfreq = float(epochs.info["sfreq"])
    return epochs, X, y, sfreq


def load_eegbci_cohort(
    subjects: List[int],
    task: str = "left_right",
    tmin: float = -1.0,
    tmax: float = 4.0,
    data_path: str | None = None,
    skip_anomalous: bool = True,
):
    """
    Load and align multiple real EEGBCI subjects for both within-subject and
    Leave-One-Subject-Out (LOSO) cross-subject BCI benchmarking.
    """
    X_list, y_list, groups_list = [], [], []
    epochs_by_subject = {}
    sfreq_ref = None
    n_times_ref = None

    for subj in subjects:
        if skip_anomalous and subj in KNOWN_ANOMALOUS_SUBJECTS:
            print(f"[SKIP] Subject {subj:03d} (known EEGBCI recording anomaly).")
            continue

        print(f"[FETCH] Loading real PhysioNet EEGBCI Subject {subj:03d} ({task})...")
        epochs, X, y, sfreq = load_eegbci_subject(
            subject=subj, task=task, tmin=tmin, tmax=tmax, data_path=data_path
        )

        if sfreq_ref is None:
            sfreq_ref = sfreq
            n_times_ref = X.shape[-1]
        elif X.shape[-1] != n_times_ref:
            min_t = min(n_times_ref, X.shape[-1])
            X = X[:, :, :min_t]
            X_list = [arr[:, :, :min_t] for arr in X_list]
            n_times_ref = min_t

        epochs_by_subject[subj] = epochs
        X_list.append(X)
        y_list.append(y)
        groups_list.append(np.full(len(y), subj, dtype=int))

    if not X_list:
        raise RuntimeError("No valid EEGBCI subjects were loaded.")

    X_all = np.concatenate(X_list, axis=0)
    y_all = np.concatenate(y_list, axis=0)
    groups_all = np.concatenate(groups_list, axis=0)
    return epochs_by_subject, X_all, y_all, groups_all, sfreq_ref


def generate_synthetic_mi_cohort(
    n_subjects: int = 5,
    n_trials_per_subject: int = 44,
    n_channels: int = 16,
    sfreq: float = 160.0,
    tmin: float = -1.0,
    tmax: float = 4.0,
    seed: int = 42,
):
    """
    Generate realistic multi-subject sensorimotor EEG trials with contralateral
    Mu (10 Hz) and Beta (20 Hz) Event-Related Desynchronization (ERD) during
    t in [0.5, 3.0] s for offline unit testing and fast dry runs.
    """
    rng = np.random.default_rng(seed)
    n_times = int(round((tmax - tmin) * sfreq)) + 1
    times = np.linspace(tmin, tmax, n_times)

    # Smooth ERD envelope active during motor imagery (0.4 s to 3.2 s post-cue)
    erd_env = 1.0 / (1.0 + np.exp(-8.0 * (times - 0.5))) * 1.0 / (1.0 + np.exp(6.0 * (times - 3.2)))

    # Shared spatial mixing patterns (simulating contralateral C3 vs C4 cortical dipoles)
    base_mix = rng.normal(0, 0.35, size=(n_channels, 4))
    left_motor_pattern = np.zeros(n_channels)
    right_motor_pattern = np.zeros(n_channels)
    left_motor_pattern[:4] = [1.0, 0.75, 0.5, 0.3]    # C3 cluster
    right_motor_pattern[4:8] = [1.0, 0.75, 0.5, 0.3]  # C4 cluster

    X_list, y_list, groups_list = [], [], []

    for subj_idx in range(1, n_subjects + 1):
        # Slight subject-specific anatomical rotation and mu-frequency shift
        subj_mu = 10.0 + rng.uniform(-0.8, 0.8)
        subj_beta = 20.0 + rng.uniform(-1.5, 1.5)
        subj_left = left_motor_pattern + rng.normal(0, 0.08, size=n_channels)
        subj_right = right_motor_pattern + rng.normal(0, 0.08, size=n_channels)

        n_half = n_trials_per_subject // 2
        y_subj = np.array([0] * n_half + [1] * (n_trials_per_subject - n_half), dtype=int)
        rng.shuffle(y_subj)

        X_subj = np.zeros((n_trials_per_subject, n_channels, n_times), dtype=np.float64)
        for i, label in enumerate(y_subj):
            # Correlated background brain activity + sensor noise
            bg_sources = rng.normal(0, 1.0, size=(4, n_times))
            noise = base_mix @ bg_sources + rng.normal(0, 0.45, size=(n_channels, n_times))

            phase_l = rng.uniform(0, 2 * np.pi)
            phase_r = rng.uniform(0, 2 * np.pi)
            mu_l = np.sin(2 * np.pi * subj_mu * times + phase_l)
            mu_r = np.sin(2 * np.pi * subj_mu * times + phase_r)
            beta_l = 0.5 * np.sin(2 * np.pi * subj_beta * times + phase_l)
            beta_r = 0.5 * np.sin(2 * np.pi * subj_beta * times + phase_r)

            # Contralateral ERD:
            # label 0 (Left Hand MI)  -> Right motor cortex (C4) desynchronizes
            # label 1 (Right Hand MI) -> Left motor cortex (C3) desynchronizes
            if label == 0:
                amp_l = 1.2 + 0.15 * erd_env
                amp_r = 1.2 - 0.72 * erd_env
            else:
                amp_l = 1.2 - 0.72 * erd_env
                amp_r = 1.2 + 0.15 * erd_env

            sig = (
                noise
                + np.outer(subj_left, amp_l * (mu_l + beta_l))
                + np.outer(subj_right, amp_r * (mu_r + beta_r))
            )
            X_subj[i] = sig * 1e-5  # Scale to realistic ~10 uV range in Volts

        X_list.append(X_subj)
        y_list.append(y_subj)
        groups_list.append(np.full(n_trials_per_subject, subj_idx, dtype=int))

    return (
        np.concatenate(X_list, axis=0),
        np.concatenate(y_list, axis=0),
        np.concatenate(groups_list, axis=0),
        times,
        sfreq,
    )
