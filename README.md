# Motor Imagery BCI Decoding Pipeline (PhysioNet EEGBCI)

A research-grade, modular Python pipeline for decoding **Motor Imagery (MI)** brain signals from real **64-channel PhysioNet EEGBCI** (`.edf`) recordings using three complementary neurocomputing paradigms:

1. **Classical CSP + Shrinkage LDA** — Spatial filtering over the `8–30 Hz` sensorimotor (Mu + Beta) rhythm band.
2. **Filter Bank CSP (FBCSP) + Mutual Information Selection + Shrinkage LDA** — Spatio-spectral decomposition across 7 sub-bands (`4–32 Hz`) with in-fold feature selection.
3. **Riemannian Geometry (SPD Tangent Space Mapping) + L2 Logistic Regression** — Projects regularized 64×64 spatial covariance matrices onto the Riemannian tangent space at the Log-Euclidean Fréchet mean.

## Dataset (Real Online Clinical/BCI Recordings)
- **Source:** [PhysioNet EEG Motor Movement/Imagery Dataset (EEGBCI)](https://physionet.org/content/eegmmidb/1.0.0/) (Schalk et al., *IEEE TBME*, 2004).
- **Specs:** 109 subjects, 64 scalp EEG channels (BCI2000 10–10 system), `160 Hz` sampling rate.
- **Automated Ingestion:** Files download automatically on first run via `mne.datasets.eegbci.load_data()` and are cached locally.
- **Supported Paradigms:**
  - `--task left_right`: Imagined Left Fist (`T1`) vs. Right Fist (`T2`) — runs `4, 8, 12`.
  - `--task hands_feet`: Imagined Both Fists (`T1`) vs. Both Feet (`T2`) — runs `6, 10, 14`.
- **Data Quality Guard:** Automatically flags/skips documented EEGBCI anomalous subjects (`88, 89, 92, 100, 104`).

## Neurophysiological & Engineering Highlights
- **Clinical Preprocessing:** 60 Hz mains notch filter (US BCI2000 acquisition), zero-phase FIR bandpass (`4–40 Hz`), `standard_1005` 3D channel coordinates, and Common Average Reference (CAR).
- **Strict Anti-Leakage Validation:** Every spatial filter, covariance reference mean, mutual-information selector, and scaler is fitted strictly inside training folds across both:
  - **Within-Subject Stratified 5-Fold CV** (individual BCI calibration setting)
  - **Cross-Subject Leave-One-Subject-Out (LOSO) CV** (zero-calibration transfer across unseen brains)
- **Interpretability & Visualization:**
  - **64-Channel CSP Spatial Patterns Topomaps** highlighting contralateral sensorimotor cortex lateralization (C3 / C4).
  - **C3 vs. C4 Morlet Wavelet TFR Maps** visualizing Mu (`8–13 Hz`) and Beta (`13–30 Hz`) Event-Related Desynchronization (ERD).
  - **Time-Resolved Sliding-Window Decoding Curve** (`-1.0 s` pre-cue to `+4.0 s` post-cue) using Accuracy, ROC-AUC, and Cohen's Kappa ($\kappa$).

## Repository Layout
```text
BCI/
├── src/
│   ├── __init__.py
│   ├── data_loader.py     # Auto-fetches real PhysioNet EEGBCI .edf files via MNE
│   ├── decoders.py        # SpatialCSP, FilterBankCSP, RiemannianTangentSpace pipelines
│   ├── evaluation.py      # Within-subject CV, LOSO transfer CV, sliding-window decoder
│   └── visualize.py       # Benchmarks, timelines, 64-ch CSP topomaps, C3/C4 Morlet TFR
├── tests/
│   └── test_pipeline.py   # End-to-end unit tests (shapes + leakage-free decoding)
├── outputs/               # Real PhysioNet benchmark plots & metrics_summary.json
├── run_pipeline.py        # CLI runner for real PhysioNet or offline synthetic demo
├── requirements.txt
└── README.md
```

## Quick Start

```bash
pip install -r requirements.txt

# 1. Run on REAL PhysioNet 64-channel EEGBCI data (auto-downloads subjects 1-5)
python run_pipeline.py --subjects 1 2 3 4 5 --task left_right --cv both

# 2. Run on Hands vs. Feet Motor Imagery across 10 subjects
python run_pipeline.py --subjects 1 2 3 4 5 6 7 8 9 10 --task hands_feet --cv both

# 3. Fast offline self-test (no internet download needed)
python run_pipeline.py --synthetic-demo
python tests/test_pipeline.py
```

## Benchmark Results (PhysioNet EEGBCI Subjects 1–5, Left vs. Right Hand MI)

Evaluated on **225 trials** across **64 EEG channels** (`160.0 Hz`, `0.5–3.0 s` active imagery window; class balance `113` Left Hand MI / `112` Right Hand MI):

### Within-Subject Stratified 5-Fold CV (Calibration Setting)

| Decoder Pipeline | Accuracy (Mean ± SD) | ROC-AUC | Cohen's Kappa ($\kappa$) |
| --- | --- | --- | --- |
| **CSP + Shrinkage LDA** | 66.7% ± 13.0% | 0.732 | 0.330 |
| **FBCSP + MI + Shrinkage LDA** | 65.8% ± 12.6% | 0.709 | 0.313 |
| **Riemannian Tangent Space + LR** | 67.1% ± 16.8% | 0.691 | 0.337 |

### Cross-Subject Leave-One-Subject-Out (LOSO — Zero-Calibration Transfer)

| Decoder Pipeline | Accuracy (Mean ± SD) | ROC-AUC | Cohen's Kappa ($\kappa$) |
| --- | --- | --- | --- |
| **CSP + Shrinkage LDA** | 48.9% ± 4.0% | 0.489 | -0.033 |
| **FBCSP + MI + Shrinkage LDA** | 41.8% ± 7.7% | 0.417 | -0.186 |
| **Riemannian Tangent Space + LR** | 50.2% ± 7.5% | 0.499 | 0.009 |

### Key Findings & Next Steps
- **Calibration vs. Zero-Calibration Gap:** Within-subject decoding reaches **67.1% accuracy (ROC-AUC up to 0.732)** with high inter-subject variance (±13.0%–16.8%), whereas zero-calibration LOSO drops to chance (~50.2%) across N=5 subjects—directly illustrating cross-subject spatial covariance shift in non-invasive EEG.
- **Small-Sample Regularization:** With ~36 training trials per fold across 64 channels, single-band **CSP + Shrinkage LDA** and **Riemannian Tangent Space + L2 LR** outperform multi-band **FBCSP**, which overfits when estimating 7 separate filter-bank covariance matrices from limited per-subject data.
- **Planned Transfer-Learning Extensions:** Scaling to 30+ subjects and adding unsupervised **Euclidean Alignment (EA)** / **Riemannian Procrustes Analysis (RPA)** to align subject covariance distributions prior to LOSO decoding.

### Visualizations

![Benchmark & Timeline](outputs/bci_benchmark_and_timeline.png)

![64-Channel CSP Topomap](outputs/subject_001_csp_topomap.png)

![C3/C4 Morlet TFR ERD](outputs/subject_001_erd_tfr_c3_c4.png)

## Outputs Generated (`outputs/`)

* `bci_benchmark_and_timeline.png` — Within-Subject vs. LOSO accuracy comparison + sliding-window decoding trajectory.
* `subject_001_csp_topomap.png` — 64-channel CSP spatial pattern scalp topographies.
* `subject_001_erd_tfr_c3_c4.png` — C3/C4 Morlet wavelet Mu/Beta ERD maps.
* `metrics_summary.json` — Structured per-subject and cohort Accuracy, ROC-AUC, and Cohen's Kappa.
