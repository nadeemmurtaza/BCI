"""
Leakage-Free BCI Evaluation Suite
---------------------------------
1. Within-Subject Stratified K-Fold CV (standard BCI calibration accuracy)
2. Cross-Subject Leave-One-Subject-Out (LOSO) CV (zero-calibration transfer)
3. Time-Resolved Sliding-Window Decoding (neurophysiological ERD timeline)

Reports Accuracy, ROC-AUC, and Cohen's Kappa (standard BCI competition metric).
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from sklearn.base import clone
from sklearn.metrics import accuracy_score, cohen_kappa_score, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold


def crop_time_window(
    X: np.ndarray, times: np.ndarray, tmin: float = 0.5, tmax: float = 3.0
) -> np.ndarray:
    """Slice epoch tensor (N, C, T) to the active motor imagery window."""
    mask = (times >= tmin) & (times <= tmax)
    if np.sum(mask) < 16:
        raise ValueError(f"Window [{tmin}, {tmax}] s contains too few samples ({np.sum(mask)}).")
    return X[:, :, mask]


def _score_predictions(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "kappa": float(cohen_kappa_score(y_true, y_pred)),
    }


def evaluate_within_subject(
    pipelines: Dict,
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    n_splits: int = 5,
    seed: int = 42,
) -> Dict[str, dict]:
    """
    Run Stratified K-Fold CV independently per subject and aggregate metrics
    across the cohort (mean +/- std across subjects).
    """
    unique_subjects = np.unique(groups)
    results = {}

    for name, pipe in pipelines.items():
        subj_scores = []
        for subj in unique_subjects:
            mask = groups == subj
            X_s, y_s = X[mask], y[mask]
            min_class = int(np.min(np.bincount(y_s)))
            folds = min(n_splits, min_class)
            if folds < 2:
                continue

            cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
            y_true_all, y_pred_all, y_prob_all = [], [], []

            for tr_idx, te_idx in cv.split(X_s, y_s):
                model = clone(pipe)
                model.fit(X_s[tr_idx], y_s[tr_idx])
                y_pred = model.predict(X_s[te_idx])
                y_prob = model.predict_proba(X_s[te_idx])[:, 1]

                y_true_all.append(y_s[te_idx])
                y_pred_all.append(y_pred)
                y_prob_all.append(y_prob)

            subj_metrics = _score_predictions(
                np.concatenate(y_true_all),
                np.concatenate(y_pred_all),
                np.concatenate(y_prob_all),
            )
            subj_metrics["subject"] = int(subj)
            subj_scores.append(subj_metrics)

        results[name] = {
            "per_subject": subj_scores,
            "mean_accuracy": float(np.mean([s["accuracy"] for s in subj_scores])),
            "std_accuracy": float(np.std([s["accuracy"] for s in subj_scores])),
            "mean_roc_auc": float(np.mean([s["roc_auc"] for s in subj_scores])),
            "mean_kappa": float(np.mean([s["kappa"] for s in subj_scores])),
        }
    return results


def evaluate_loso(
    pipelines: Dict,
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
) -> Dict[str, dict]:
    """
    Leave-One-Subject-Out (LOSO) cross-validation: trains on N-1 subjects and
    evaluates zero-calibration generalization on the unseen held-out subject.
    """
    unique_subjects = np.unique(groups)
    if len(unique_subjects) < 2:
        return {}

    logo = LeaveOneGroupOut()
    results = {}

    for name, pipe in pipelines.items():
        fold_scores = []
        for tr_idx, te_idx in logo.split(X, y, groups):
            held_out_subj = int(groups[te_idx][0])
            model = clone(pipe)
            model.fit(X[tr_idx], y[tr_idx])
            y_pred = model.predict(X[te_idx])
            y_prob = model.predict_proba(X[te_idx])[:, 1]

            metrics = _score_predictions(y[te_idx], y_pred, y_prob)
            metrics["subject"] = held_out_subj
            fold_scores.append(metrics)

        results[name] = {
            "per_subject": fold_scores,
            "mean_accuracy": float(np.mean([s["accuracy"] for s in fold_scores])),
            "std_accuracy": float(np.std([s["accuracy"] for s in fold_scores])),
            "mean_roc_auc": float(np.mean([s["roc_auc"] for s in fold_scores])),
            "mean_kappa": float(np.mean([s["kappa"] for s in fold_scores])),
        }
    return results


def sliding_window_decoding(
    pipeline,
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    times: np.ndarray,
    win_len_s: float = 1.0,
    step_s: float = 0.25,
    n_splits: int = 5,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute time-resolved within-subject decoding accuracy across sliding
    windows from pre-cue baseline through motor imagery execution.
    """
    t_start = float(times[0])
    t_end = float(times[-1])
    win_starts = np.arange(t_start, t_end - win_len_s + 1e-6, step_s)
    centers = win_starts + 0.5 * win_len_s

    unique_subjects = np.unique(groups)
    acc_matrix = np.zeros((len(unique_subjects), len(win_starts)), dtype=np.float64)

    for s_idx, subj in enumerate(unique_subjects):
        mask = groups == subj
        X_s, y_s = X[mask], y[mask]
        cv = StratifiedKFold(n_splits=min(n_splits, int(np.min(np.bincount(y_s)))), shuffle=True, random_state=seed)

        for w_idx, ws in enumerate(win_starts):
            X_w = crop_time_window(X_s, times, ws, ws + win_len_s)
            fold_accs = []
            for tr_idx, te_idx in cv.split(X_w, y_s):
                model = clone(pipeline)
                model.fit(X_w[tr_idx], y_s[tr_idx])
                fold_accs.append(accuracy_score(y_s[te_idx], model.predict(X_w[te_idx])))
            acc_matrix[s_idx, w_idx] = float(np.mean(fold_accs))

    return centers, np.mean(acc_matrix, axis=0), np.std(acc_matrix, axis=0)
