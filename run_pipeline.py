"""
End-to-End Motor Imagery BCI Pipeline (PhysioNet EEGBCI)
--------------------------------------------------------
Usage:
  # Real 64-channel PhysioNet EEGBCI download + full benchmark + scalp topomaps/TFR
  python run_pipeline.py --subjects 1 2 3 4 5 --task left_right --cv both

  # Offline self-test on synthetic contralateral Mu/Beta ERD cohort
  python run_pipeline.py --synthetic-demo
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from src.data_loader import (
    TASK_LABELS,
    generate_synthetic_mi_cohort,
    load_eegbci_cohort,
)
from src.decoders import build_decoder_pipelines
from src.evaluation import (
    crop_time_window,
    evaluate_loso,
    evaluate_within_subject,
    sliding_window_decoding,
)
from src.visualize import plot_benchmark_and_timeline, plot_mne_neurophysiology


def print_summary_table(title: str, results: dict):
    print(f"\n{'=' * 72}")
    print(title)
    print(f"{'=' * 72}")
    print(f"{'Decoder Pipeline':<34} | {'Accuracy':<14} | {'ROC-AUC':<8} | {'Kappa':<7}")
    print("-" * 72)
    for name, m in results.items():
        acc_str = f"{m['mean_accuracy']*100:5.1f}% ± {m['std_accuracy']*100:4.1f}%"
        print(f"{name:<34} | {acc_str:<14} | {m['mean_roc_auc']:<8.3f} | {m['mean_kappa']:<7.3f}")
    print("=" * 72)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Motor Imagery BCI Pipeline on Real PhysioNet EEGBCI Data")
    parser.add_argument("--subjects", type=int, nargs="+", default=[1, 2, 3, 4, 5], help="EEGBCI subject IDs (1-109)")
    parser.add_argument("--task", type=str, default="left_right", choices=["left_right", "hands_feet"], help="Motor imagery task")
    parser.add_argument("--cv", type=str, default="both", choices=["within", "loso", "both"], help="Validation protocol")
    parser.add_argument("--tmin", type=float, default=0.5, help="Active imagery decoding start (s)")
    parser.add_argument("--tmax", type=float, default=3.0, help="Active imagery decoding end (s)")
    parser.add_argument("--data-path", type=str, default=None, help="Optional cache directory for PhysioNet EDF files")
    parser.add_argument("--output-dir", type=str, default="outputs", help="Directory for figures & JSON metrics")
    parser.add_argument("--synthetic-demo", action="store_true", help="Run offline validation on synthetic contralateral ERD cohort")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    if args.synthetic_demo:
        print("[MODE] Offline Synthetic Contralateral ERD Demo (5 subjects, 16 channels, 160 Hz)")
        X_full, y, groups, times, sfreq = generate_synthetic_mi_cohort(n_subjects=5)
        epochs_by_subject = {}
        task_title = "Synthetic Contralateral ERD Demo (5 Subjects)"
        class_labels = ("Left Hand MI (Sim)", "Right Hand MI (Sim)")
    else:
        print(f"[MODE] Real PhysioNet EEGBCI Dataset | Subjects: {args.subjects} | Task: {args.task}")
        epochs_by_subject, X_full, y, groups, sfreq = load_eegbci_cohort(
            subjects=args.subjects,
            task=args.task,
            tmin=-1.0,
            tmax=4.0,
            data_path=args.data_path,
        )
        first_ep = next(iter(epochs_by_subject.values()))
        times = first_ep.times[:X_full.shape[-1]]
        class_labels = TASK_LABELS[args.task]
        task_title = f"PhysioNet EEGBCI ({class_labels[0]} vs {class_labels[1]}, N={len(epochs_by_subject)})"

    print(f"[DATA] Loaded tensor X={X_full.shape} (trials, channels, times) @ {sfreq:.1f} Hz | Class balance: {int((y==0).sum())}/{int((y==1).sum())}")

    X_active = crop_time_window(X_full, times, tmin=args.tmin, tmax=args.tmax)
    pipelines = build_decoder_pipelines(sfreq=sfreq, n_channels=X_full.shape[1])

    within_res = {}
    loso_res = {}

    if args.cv in ("within", "both"):
        within_res = evaluate_within_subject(pipelines, X_active, y, groups, n_splits=5)
        print_summary_table("Within-Subject Stratified 5-Fold CV (Calibration Setting)", within_res)

    if args.cv in ("loso", "both"):
        loso_res = evaluate_loso(pipelines, X_active, y, groups)
        if loso_res:
            print_summary_table("Cross-Subject Leave-One-Subject-Out (LOSO — Zero-Calibration Transfer)", loso_res)

    print("\n[TIME] Computing time-resolved sliding-window decoding curve...")
    centers, win_mean, win_std = sliding_window_decoding(
        pipelines["CSP + Shrinkage LDA"], X_full, y, groups, times, win_len_s=1.0, step_s=0.25
    )

    bench_plot = os.path.join(args.output_dir, "bci_benchmark_and_timeline.png")
    plot_benchmark_and_timeline(
        within_res,
        loso_res,
        centers,
        win_mean,
        win_std,
        task_title,
        bench_plot,
    )
    print(f"[PLOT] Saved benchmark & timeline figure -> {bench_plot}")

    # Generate MNE 64-channel scalp topomaps & C3/C4 Morlet TFR plots when real EEGBCI epochs exist
    if epochs_by_subject:
        rep_subj = next(iter(epochs_by_subject.keys()))
        csp_path = os.path.join(args.output_dir, f"subject_{rep_subj:03d}_csp_topomap.png")
        tfr_path = os.path.join(args.output_dir, f"subject_{rep_subj:03d}_erd_tfr_c3_c4.png")
        plot_mne_neurophysiology(epochs_by_subject[rep_subj], class_labels, csp_path, tfr_path)
        print(f"[PLOT] Saved 64-ch CSP topomap -> {csp_path}")
        print(f"[PLOT] Saved C3/C4 Morlet ERD map -> {tfr_path}")

    metrics_path = os.path.join(args.output_dir, "metrics_summary.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "task": task_title,
                "n_trials": int(len(y)),
                "n_channels": int(X_full.shape[1]),
                "sfreq": sfreq,
                "within_subject": within_res,
                "loso": loso_res,
            },
            f,
            indent=2,
        )
    print(f"[DONE] Saved structured metrics -> {metrics_path}")


if __name__ == "__main__":
    main()
