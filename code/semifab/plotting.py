"""Publication-grade Matplotlib figures (classic IEEE Transactions Serif style).

100% real public datasets across all 4 publication figures:
  1. CWRU 12 kHz Bearing Vibration (Real)
  2. UCI ZeMA Hydraulic Pump & Cooling System (Real)
  3. UCI Steel Smart Factory + UCI Water Treatment Plant (Real)
  4. UCI SECOM Semiconductor Wafer Fab (Real)
"""

from __future__ import annotations

import io

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .data import CwruSpectraSplit
from .training import (
    SecomEvalResult,
    SteelIdleEvalResult,
    VibrationEvalResult,
    WaterPlantEvalResult,
    ZemaEvalResult,
)

# Restrained academic/engineering palette (colorblind-safe + grayscale distinct)
NAVY = "#1f4e79"
SAGE = "#1e6b52"
CRIMSON = "#a93226"
OCHRE = "#b7791f"
SLATE = "#4a5568"
CHARCOAL = "#1a202c"
LIGHT_GRAY = "#cbd5e0"


def apply_ieee_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Serif",
        "mathtext.fontset": "stix",
        "axes.unicode_minus": False,
        "font.size": 8.6,
        "axes.titlesize": 9.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "axes.edgecolor": "#222222",
        "axes.linewidth": 0.75,
        "axes.facecolor": "#ffffff",
        "figure.facecolor": "#ffffff",
        "axes.grid": True,
        "grid.color": "#94a3b8",
        "grid.alpha": 0.28,
        "grid.linewidth": 0.5,
        "grid.linestyle": "--",
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "legend.frameon": True,
        "legend.facecolor": "#ffffff",
        "legend.edgecolor": "#94a3b8",
        "legend.framealpha": 0.94,
        "legend.fontsize": 7.4,
        "lines.linewidth": 1.5,
    })


def _style_box(ax: plt.Axes, keep_right: bool = False) -> None:
    for side in ("top", "bottom", "left", "right"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_linewidth(0.75)
        ax.spines[side].set_color("#222222")
    ax.tick_params(direction="in", top=True, right=not keep_right)


def _to_png_bytes(fig: plt.Figure) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=300, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)
    return buf.getvalue()


def plot_cwru_vibration(split: CwruSpectraSplit, res: VibrationEvalResult) -> bytes:
    apply_ieee_style()
    freqs_khz = np.linspace(0.0, 6.0, 256)
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 6.6), dpi=300)

    ax = axes[0, 0]
    ax.plot(freqs_khz, split.x_norm_raw_test.mean(0), color=NAVY, lw=1.6, label="Baseline (97.mat)")
    ax.plot(freqs_khz, split.x_inner_raw.mean(0), color=CRIMSON, lw=1.4, label="Inner-race fault (105.mat)")
    ax.plot(freqs_khz, split.x_outer_raw.mean(0), color=OCHRE, lw=1.3, ls="--", label="Outer-race fault (130.mat)")
    ax.set_title("(a) Mean Log-FFT Vibration Spectra (Real 12 kHz CWRU)", loc="left")
    ax.set_xlabel("Frequency (kHz)")
    ax.set_ylabel("Log-magnitude")
    ax.legend(loc="upper right")
    _style_box(ax)

    ax = axes[0, 1]
    ax.plot(range(1, len(res.train_losses) + 1), res.train_losses, color=NAVY, lw=1.8)
    ax.set_title(f"(b) 1D-CNN Autoencoder Convergence ({res.params:,} params)", loc="left")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Reconstruction MSE loss")
    _style_box(ax)

    ax = axes[1, 0]
    ix = np.arange(len(res.test_errors))
    n_norm = res.n_normal_test
    ax.semilogy(ix[:n_norm], res.test_errors[:n_norm], color=NAVY, lw=1.2, label=f"Normal test (n={n_norm})")
    ax.semilogy(ix[n_norm:], res.test_errors[n_norm:], color=CRIMSON, lw=1.2, label=f"Fault test (n={len(ix)-n_norm})")
    ax.axhline(res.threshold, color=CHARCOAL, ls="--", lw=1.2, label=f"$3\\sigma$ threshold ({res.threshold:.3f})")
    ax.axvline(n_norm, color=SLATE, ls=":", lw=1.0)
    ax.set_title("(c) Unsupervised Reconstruction Error (Log Scale)", loc="left")
    ax.set_xlabel("Evaluation window index")
    ax.set_ylabel("MSE (log scale)")
    ax.legend(loc="upper left")
    _style_box(ax)

    ax = axes[1, 1]
    ax.plot(res.fpr_curve, res.tpr_curve, color=SAGE, lw=2.0, label=f"1D-CNN AE (AUC = {res.roc_auc:.4f})")
    ax.plot([0, 1], [0, 1], color=LIGHT_GRAY, ls="--", lw=1.0, label="Chance")
    summary = (
        f"AUC: {res.roc_auc:.4f}\n"
        f"F1: {res.f1:.4f}\n"
        f"Precision: {res.precision:.4f}\n"
        f"Recall: {res.recall:.4f}\n"
        f"FPR: {res.fpr * 100:.2f}%"
    )
    ax.text(
        0.55, 0.26, summary,
        fontsize=7.8, color=CHARCOAL, linespacing=1.35,
        bbox=dict(boxstyle="square,pad=0.45", fc="#ffffff", ec="#4a5568", lw=0.65),
    )
    ax.set_title("(d) Receiver Operating Characteristic (Unseen CWRU)", loc="left")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.legend(loc="lower right")
    _style_box(ax)

    fig.tight_layout(pad=1.3)
    return _to_png_bytes(fig)


def plot_zema_pump_cbf(res: ZemaEvalResult) -> bytes:
    """3-panel IEEE figure on 100% REAL UCI ZeMA Pump & Cooling System (DOI: 10.24432/C5CW21)."""
    apply_ieee_style()
    fig, axes = plt.subplots(3, 1, figsize=(10.2, 7.6), dpi=300)

    # (a) Thermal safety trajectory evaluated on real held-out ZeMA pump cycles
    ax = axes[0]
    ax.axhspan(28.0, res.temp_guard_c, color=CRIMSON, alpha=0.09, label=f"Under-temp zone (< {res.temp_guard_c:.0f} °C)")
    ax.axhline(res.temp_guard_c, color=CRIMSON, ls="--", lw=1.1, label=f"CBF guard ({res.temp_guard_c:.1f} °C)")
    ax.plot(res.test_cycles, res.real_temp_c, color=SLATE, ls=":", lw=1.2, label="Measured ZeMA TS1 (baseline)")
    ax.plot(res.test_cycles, res.t_naive, color=OCHRE, ls="-.", lw=1.3, label=f"Unconstrained RL ({res.violations_naive} violations)")
    ax.plot(res.test_cycles, res.t_cbf, color=SAGE, lw=1.7, label=f"Offline CQL + CBF ({res.violations_cbf} violations)")
    ax.set_ylim(29.0, max(62.0, float(res.real_temp_c.max()) + 4.0))
    ax.set_ylabel("Pump temp TS1 (°C)")
    ax.set_title(
        f"(a) Real UCI ZeMA Thermal Envelope (Empirical $R^2={res.thermal_r2:.3f}$, MAE={res.thermal_mae_c:.2f} °C)",
        loc="left",
    )
    ax.legend(loc="upper right", ncol=2, fontsize=7.0)
    _style_box(ax)

    # (b) Real measured motor power EPS1 vs CBF-clamped modulated power
    ax = axes[1]
    ax.plot(res.test_cycles, res.real_power_kw, color=SLATE, ls="--", lw=1.2, label="Measured ZeMA motor EPS1 (baseline)")
    ax.plot(res.test_cycles, res.safe_power_kw, color=NAVY, lw=1.6, label=f"Offline CQL + CBF modulated (-{res.avg_power_cut_pct:.1f}% avg)")
    ax.fill_between(res.test_cycles, res.safe_power_kw, res.real_power_kw, color=NAVY, alpha=0.11)
    ax.set_xlabel("Held-out real ZeMA 60 s operating cycle index (n = 552)")
    ax.set_ylabel("Motor power (kW)")
    ax.set_title("(b) Real ZeMA Electric Motor Load Reduction Under Thermal CBF Guard", loc="left")
    ax.legend(loc="lower right", fontsize=7.4)
    _style_box(ax)

    # (c) Multi-sensor 1D-CNN diagnosis accuracy on real ZeMA Cooler & Pump Leakage faults
    ax = axes[2]
    cm = res.cooler_cm
    per_cls = [100.0 * cm[i, i] / max(1, cm[i].sum()) for i in range(3)]
    labels = [
        "Cooler 3%\n(near-fail)",
        "Cooler 20%\n(degraded)",
        "Cooler 100%\n(optimal)",
        "Cooler overall\n(macro F1)",
        "Pump leakage\n(3-class acc)",
    ]
    vals = [per_cls[0], per_cls[1], per_cls[2], res.cooler_f1 * 100.0, res.pump_leak_acc * 100.0]
    colors = [CRIMSON, OCHRE, SAGE, NAVY, SLATE]
    bars = ax.bar(range(5), vals, width=0.55, color=colors, alpha=0.88, edgecolor=CHARCOAL, lw=0.7)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2.0, v + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.8)
    ax.set_xticks(range(5))
    ax.set_xticklabels(labels, fontsize=7.6)
    ax.set_ylim(0, 114)
    ax.set_ylabel("Held-out score (%)")
    ax.set_title(
        f"(c) Multi-Sensor 1D-CNN Fault Diagnosis on Real ZeMA 8-Sensor Cycles ({res.cnn_params:,} params)",
        loc="left",
    )
    _style_box(ax)

    fig.tight_layout(pad=1.15)
    return _to_png_bytes(fig)


def plot_steel_and_water(steel_res: SteelIdleEvalResult, water_res: WaterPlantEvalResult) -> bytes:
    """4-panel IEEE figure on 100% REAL UCI Steel Smart Factory + UCI Water Treatment Plant."""
    apply_ieee_style()
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 6.9), dpi=300)

    # (a) Real Korean Smart Factory 1-hour-ahead load envelope forecast
    ax = axes[0, 0]
    start_i = 120
    k = 120
    xk = np.arange(k) * 0.5  # hours (30-min stride)
    ax.plot(xk, steel_res.y_test[start_i : start_i + k], color=CHARCOAL, lw=1.2, label="Actual factory load (real kWh)")
    ax.plot(xk, steel_res.pred_mse[start_i : start_i + k], color=OCHRE, lw=1.2, ls="--", label=f"MSE mean ({steel_res.overpredict_mse_pct:.1f}% under)")
    ax.plot(xk, steel_res.pred_q10[start_i : start_i + k], color=SAGE, lw=1.6, label=f"Pinball q=0.90 ({steel_res.overpredict_q10_pct:.1f}% under)")
    ax.set_title(f"(a) Real Factory 1 h Load Envelope LSTM ({steel_res.params:,} params, UCI Steel)", loc="left")
    ax.set_xlabel("Chronological test hours (Oct–Dec real plant log)")
    ax.set_ylabel("15-min load (kWh)")
    ax.legend(loc="upper right", fontsize=6.7)
    _style_box(ax)

    # (b) Risk reduction on real Korean factory test set
    ax = axes[0, 1]
    xb = np.arange(2)
    b1 = ax.bar(xb - 0.17, [steel_res.overpredict_mse_pct, steel_res.delay_risk_mse_pct],
                width=0.32, color=OCHRE, alpha=0.88, edgecolor=CHARCOAL, lw=0.7, label="MSE loss")
    b2 = ax.bar(xb + 0.17, [steel_res.overpredict_q10_pct, steel_res.delay_risk_q10_pct],
                width=0.32, color=SAGE, alpha=0.88, edgecolor=CHARCOAL, lw=0.7, label="Pinball loss (q=0.90)")
    for grp in (b1, b2):
        for bar in grp:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, h + 1.3, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.9)
    ax.set_xticks(xb)
    ax.set_xticklabels(["Underprediction\nrate (%)", "Severe surge miss\n(>15 kWh under, %)"])
    ax.set_ylim(0, max(68.0, steel_res.overpredict_mse_pct + 14.0))
    ax.set_ylabel("Share of test steps (%)")
    ax.set_title(f"(b) Quantile Capacity-Safety Gain (n={steel_res.n_test:,} real steps)", loc="left")
    ax.legend(loc="upper right")
    _style_box(ax)

    # (c) Real Spanish Water Treatment Plant conductivity trace + probe dropout despiker
    ax = axes[1, 0]
    days = np.arange(len(water_res.real_cond_trace))
    ax.axhline(water_res.cond_p33_thr, color=SAGE, ls=":", lw=1.1, label=f"High-purity thr ({water_res.cond_p33_thr:.0f} µS/cm)")
    ax.axhline(water_res.cond_p66_thr, color=CRIMSON, ls=":", lw=1.1, label=f"High-load thr ({water_res.cond_p66_thr:.0f} µS/cm)")
    ax.plot(days, water_res.glitched_cond_trace, color=CRIMSON, lw=0.9, alpha=0.65, label="Glitched probe (dropouts)")
    ax.plot(days, water_res.despiked_cond_trace, color=NAVY, lw=1.5, label="Despiker output (held)")
    ax.set_xlabel("Chronological held-out plant day (UCI Water)")
    ax.set_ylabel("Effluent conductivity (µS/cm)")
    ax.set_title(f"(c) Real Water Plant Conductivity & Probe-Dropout Guard", loc="left")
    ax.legend(loc="upper right", fontsize=6.7, ncol=2)
    ax.set_ylim(0, float(water_res.real_cond_trace.max()) * 1.24)
    _style_box(ax)

    # (d) Real Water Plant 1D-CNN + Glitch Stress Test summary
    ax = axes[1, 1]
    n_gl = water_res.total_injected_glitches
    vals = [
        100.0 * water_res.fixed_thr_leaks / max(1, n_gl),
        100.0 * water_res.ai_despiker_leaks / max(1, n_gl),
        water_res.phase_accuracy * 100.0,
        100.0 - water_res.dirty_leak_pct,
    ]
    colors = [CRIMSON, SAGE, NAVY, SLATE]
    bars = ax.bar(range(4), vals, width=0.56, color=colors, alpha=0.88, edgecolor=CHARCOAL, lw=0.7)
    lbls = [
        f"{water_res.fixed_thr_leaks}/{n_gl}",
        f"{water_res.ai_despiker_leaks}/{n_gl}",
        f"{water_res.phase_accuracy*100:.1f}%",
        f"{100.0 - water_res.dirty_leak_pct:.1f}%",
    ]
    for bar, v, lbl in zip(bars, vals, lbls):
        ax.text(bar.get_x() + bar.get_width() / 2.0, v + 2.0, lbl, ha="center", va="bottom", fontsize=7.9)
    ax.set_xticks(range(4))
    ax.set_xticklabels([
        "Fixed thr.\nfalse-clean",
        "AI + despiker\nfalse-clean",
        "3-tier purity\naccuracy",
        "High-load\nrejection",
    ], fontsize=7.4)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Rate / Accuracy (%)")
    ax.set_title(
        f"(d) Real Water Plant Stress Test ({water_res.params:,} params, n={water_res.n_test})",
        loc="left",
    )
    _style_box(ax)

    fig.tight_layout(pad=1.35)
    return _to_png_bytes(fig)


def plot_secom_benchmark(res: SecomEvalResult) -> bytes:
    apply_ieee_style()
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.8), dpi=300)

    ax = axes[0]
    ax.plot(range(1, len(res.dae_losses) + 1), res.dae_losses, color=NAVY, lw=1.6, label="DAE (MSE)")
    ax_r = ax.twinx()
    ax_r.plot(range(1, len(res.mlp_losses) + 1), res.mlp_losses, color=SAGE, lw=1.5, ls="--", label="Weighted MLP (BCE)")
    ax_r.grid(False)
    ax_r.spines["top"].set_visible(True)
    ax_r.spines["top"].set_color("#222222")
    ax_r.spines["right"].set_color("#222222")
    ax_r.tick_params(direction="in", right=True)
    ax_r.set_ylabel("Weighted BCE loss", color=SAGE)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("DAE MSE loss", color=NAVY)
    ax.set_title("(a) Training Convergence", loc="left")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.3)
    _style_box(ax, keep_right=True)

    ax = axes[1]
    palette = {"Balanced RF": NAVY, "Weighted MLP": SAGE, "Unsupervised DAE": OCHRE}
    styles = {"Balanced RF": "-", "Weighted MLP": "--", "Unsupervised DAE": "-."}
    for name, (fx, ty, auc_v) in res.roc_curves.items():
        ax.plot(fx, ty, color=palette[name], ls=styles[name], lw=1.6, label=f"{name} ({auc_v:.3f})")
    ax.plot([0, 1], [0, 1], color=LIGHT_GRAY, ls=":", lw=1.0, label="Chance (0.500)")
    ax.set_title("(b) Chronological Test ROC (UCI SECOM)", loc="left")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.legend(loc="lower right", fontsize=7.2)
    _style_box(ax)

    ax = axes[2]
    x_pos = np.arange(len(res.triage_pcts))
    bars = ax.bar(
        x_pos, res.triage_recalls, width=0.56,
        color=NAVY, alpha=0.85, edgecolor=CHARCOAL, linewidth=0.7,
        label=res.best_model_name,
    )
    for bar, val in zip(bars, res.triage_recalls):
        ax.text(bar.get_x() + bar.get_width() / 2.0, val + 2.0, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.8)
    ax.plot(x_pos, res.triage_pcts, color=CRIMSON, ls="--", marker="o", ms=4.0, lw=1.3, label="Random triage")
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"Top {p}%" for p in res.triage_pcts])
    ax.set_ylim(0, 82)
    ax.set_ylabel("Captured real fails (%)")
    ax.set_title(f"(c) Yield-Risk Triage (n={res.n_test}, {res.n_fails} fails)", loc="left")
    ax.legend(loc="upper left", fontsize=7.3)
    _style_box(ax)

    fig.tight_layout(pad=1.2)
    return _to_png_bytes(fig)
