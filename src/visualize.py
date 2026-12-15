"""
Neurophysiological & BCI Benchmark Visualization
------------------------------------------------
Generates publication-ready plots:
  1. Model benchmark comparison (Within-Subject CV vs. Cross-Subject LOSO)
  2. Time-resolved sliding-window decoding curve (highlighting cue onset & ERD peak)
  3. 64-channel CSP spatial patterns topomap (MNE real-data mode)
  4. C3 vs C4 Morlet wavelet Mu/Beta ERD time-frequency maps (MNE real-data mode)
"""

from __future__ import annotations

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_benchmark_and_timeline(
    within_res: dict,
    loso_res: dict,
    win_centers: np.ndarray,
    win_mean: np.ndarray,
    win_std: np.ndarray,
    task_title: str,
    output_path: str,
):
    """Save a 2-panel summary figure: Model Benchmark + Sliding-Window Decoding Curve."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    fig.suptitle(f"Motor Imagery BCI Decoding Benchmark — {task_title}", fontsize=13, fontweight="bold", y=0.98)

    # Panel A: Model Comparison Bar Chart
    primary_res = within_res if within_res else loso_res
    primary_label = "Within-Subject (5-Fold CV)" if within_res else "Cross-Subject (LOSO)"
    show_secondary = bool(within_res and loso_res)

    model_names = list(primary_res.keys())
    short_names = [m.replace(" + ", "\n+ ") for m in model_names]
    x = np.arange(len(model_names))
    width = 0.34

    p_means = [primary_res[m]["mean_accuracy"] * 100.0 for m in model_names]
    p_stds = [primary_res[m]["std_accuracy"] * 100.0 for m in model_names]

    bars1 = axes[0].bar(
        x - (width / 2 if show_secondary else 0),
        p_means,
        width=width if show_secondary else 0.5,
        yerr=p_stds,
        capsize=4,
        color="#1F4E79" if within_res else "#E07A22",
        edgecolor="#222222",
        label=primary_label,
    )
    for bar, val, std in zip(bars1, p_means, p_stds):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + std + 1.5, f"{val:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")

    if show_secondary:
        l_means = [loso_res[m]["mean_accuracy"] * 100.0 for m in model_names]
        l_stds = [loso_res[m]["std_accuracy"] * 100.0 for m in model_names]
        bars2 = axes[0].bar(
            x + width / 2,
            l_means,
            width=width,
            yerr=l_stds,
            capsize=4,
            color="#E07A22",
            edgecolor="#222222",
            label="Cross-Subject (LOSO)",
        )
        for bar, val, std in zip(bars2, l_means, l_stds):
            axes[0].text(bar.get_x() + bar.get_width() / 2, val + std + 1.5, f"{val:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")

    axes[0].axhline(50.0, color="#666666", linestyle="--", linewidth=1.1, label="Chance Level (50%)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short_names, fontsize=8.5)
    axes[0].set_ylim(25, 105)
    axes[0].set_ylabel("Classification Accuracy (%)")
    axes[0].set_title("A. Decoder Performance (Mean ± SD)", fontsize=10.5, loc="left")
    axes[0].legend(loc="lower right", fontsize=8)
    axes[0].grid(axis="y", alpha=0.25)

    # Panel B: Time-Resolved Decoding Trajectory
    mean_pct = win_mean * 100.0
    std_pct = win_std * 100.0
    axes[1].plot(win_centers, mean_pct, color="#2E7D32", linewidth=2.2, marker="o", markersize=4, label="CSP + LDA (1.0 s sliding window)")
    axes[1].fill_between(win_centers, np.clip(mean_pct - std_pct, 0, 100), np.clip(mean_pct + std_pct, 0, 100), color="#2E7D32", alpha=0.18)
    axes[1].axvline(0.0, color="#C62828", linestyle="--", linewidth=1.3, label="Motor Imagery Cue Onset (t = 0 s)")
    axes[1].axhline(50.0, color="#666666", linestyle=":", linewidth=1.1, label="Chance Level (50%)")
    axes[1].axvspan(0.5, 3.0, color="#FFF3CD", alpha=0.35, label="Primary Decoding Window (0.5–3.0 s)")
    axes[1].set_ylim(35, 105)
    axes[1].set_xlabel("Window Center Time Relative to Cue (s)")
    axes[1].set_ylabel("Decoding Accuracy (%)")
    axes[1].set_title("B. Time-Resolved Motor Imagery Decodability", fontsize=10.5, loc="left")
    axes[1].legend(loc="lower right", fontsize=8)
    axes[1].grid(alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_mne_neurophysiology(
    epochs,
    class_labels: tuple[str, str],
    csp_topomap_path: str,
    erd_tfr_path: str,
):
    """
    Generate real-data 64-channel scalp neurophysiology figures using MNE-Python:
      1. CSP Spatial Patterns Topomap (motor cortex lateralization over C3 / C4)
      2. C3 & C4 Morlet Wavelet Time-Frequency ERD Maps (% power change vs pre-cue baseline)
    """
    from mne.decoding import CSP

    # 1. CSP Spatial Pattern Topomaps (8-30 Hz active imagery window)
    ep_mi = epochs.copy().filter(8.0, 30.0, verbose="ERROR").crop(0.5, 3.0)
    X_mi = ep_mi.get_data(copy=True)
    y_mi = ep_mi.events[:, -1]

    csp = CSP(n_components=4, reg="ledoit_wolf", log=True, norm_trace=False)
    csp.fit(X_mi, y_mi)
    fig_csp = csp.plot_patterns(
        ep_mi.info,
        components=list(range(csp.n_components)),
        ch_type="eeg",
        units="Patterns (AU)",
        size=2.2,
        show=False,
    )
    fig_csp.suptitle("Common Spatial Patterns (CSP) — 64-Channel Sensorimotor Topographies", fontsize=11, fontweight="bold", y=1.02)
    fig_csp.savefig(csp_topomap_path, dpi=180, bbox_inches="tight")
    plt.close(fig_csp)

    # 2. C3 & C4 Morlet Wavelet ERD Maps (modern MNE compute_tfr API)
    freqs = np.arange(6.0, 33.0, 1.0)
    n_cycles = freqs / 2.0
    available = [ch for ch in ("C3", "C4") if ch in epochs.ch_names]
    if len(available) < 2:
        return

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True, sharey=True)
    fig.suptitle("Contralateral Mu/Beta Event-Related Desynchronization (Morlet TFR)", fontsize=12, fontweight="bold")

    for row_idx, (ev_key, label) in enumerate([("T1", class_labels[0]), ("T2", class_labels[1])]):
        tfr = epochs[ev_key].compute_tfr(
            method="morlet",
            freqs=freqs,
            n_cycles=n_cycles,
            picks=available,
            average=True,
            return_itc=False,
            verbose="ERROR",
        )
        tfr.apply_baseline(baseline=(-0.8, -0.1), mode="percent", verbose="ERROR")
        for col_idx, ch in enumerate(available):
            ax = axes[row_idx, col_idx]
            ch_i = tfr.ch_names.index(ch)
            data_pct = tfr.data[ch_i] * 100.0
            im = ax.pcolormesh(tfr.times, freqs, data_pct, cmap="RdBu_r", vmin=-50, vmax=50, shading="auto")
            ax.axvline(0.0, color="black", linestyle="--", linewidth=1.1)
            ax.axhline(8.0, color="#333333", linestyle=":", linewidth=0.8)
            ax.axhline(13.0, color="#333333", linestyle=":", linewidth=0.8)
            ax.set_title(f"{label} — Electrode {ch}", fontsize=10)
            if col_idx == 0:
                ax.set_ylabel("Frequency (Hz)")
            if row_idx == 1:
                ax.set_xlabel("Time Relative to Cue (s)")

    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.85, pad=0.02)
    cbar.set_label("Power Change vs Baseline (% ERD/ERS)")
    fig.savefig(erd_tfr_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
