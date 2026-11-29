"""100% real public industrial & semiconductor dataset loaders (zero synthetic generators).

Datasets loaded directly from primary academic repositories:
  1. CWRU Bearing Data Center (12 kHz vibration, DOI: 10.1016/j.ymssp.2015.04.021)
  2. UCI SECOM Semiconductor Manufacturing (DOI: 10.24432/C54305)
  3. UCI ZeMA Hydraulic Pump & Cooling Systems (DOI: 10.24432/C5CW21)
  4. UCI Steel Industry Smart Factory Energy (DOI: 10.24432/C52G8C)
  5. UCI Water Treatment Plant Sensors (DOI: 10.24432/C5G88B)
"""

from __future__ import annotations

import csv
import io
import logging
import math
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import requests
import scipy.io as sio

from .config import (
    SecomConfig,
    SteelIdleConfig,
    VibrationConfig,
    WaterPlantConfig,
    ZemaPumpConfig,
)

logger = logging.getLogger(__name__)


@dataclass
class CwruSpectraSplit:
    x_train_norm: np.ndarray
    x_test_norm: np.ndarray
    y_test: np.ndarray
    x_norm_raw_test: np.ndarray
    x_inner_raw: np.ndarray
    x_outer_raw: np.ndarray


@dataclass
class SecomSplit:
    x_train: np.ndarray
    y_train: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    kept_sensors: int
    raw_sensors: int


@dataclass
class ZemaHydraulicSplit:
    """Real ZeMA 60-second pump/cooling cycles with block-chronological train/test split."""

    x_train: np.ndarray          # (N_tr, 8, 60) standardized multi-sensor traces
    y_cooler_train: np.ndarray   # (N_tr,) {0: 3% fail, 1: 20% degraded, 2: 100% healthy}
    y_pump_train: np.ndarray     # (N_tr,) {0: ok, 1: weak leak, 2: severe leak}
    x_test: np.ndarray           # (N_te, 8, 60)
    y_cooler_test: np.ndarray
    y_pump_test: np.ndarray
    # Cycle-mean real physical quantities (for empirical thermal model & CQL+CBF)
    train_temp_c: np.ndarray     # Real TS1 mean (°C)
    train_power_kw: np.ndarray   # Real EPS1 mean (kW)
    train_cool_kw: np.ndarray    # Real CP mean (kW)
    train_flow_lpm: np.ndarray   # Real FS1 mean (L/min)
    test_temp_c: np.ndarray
    test_power_kw: np.ndarray
    test_cool_kw: np.ndarray
    test_flow_lpm: np.ndarray
    test_cool_eff: np.ndarray    # Real CE mean (%)


@dataclass
class SteelIdleSplit:
    """Real 1-year Korean smart-factory remaining low-load duration sequences."""

    x_train: np.ndarray  # (N_tr, seq_len, 7)
    y_train: np.ndarray  # (N_tr,) remaining Light_Load minutes
    x_test: np.ndarray
    y_test: np.ndarray
    total_raw_rows: int


@dataclass
class WaterPlantSplit:
    """Real Spanish industrial water treatment plant multi-sensor chronological split."""

    x_train: np.ndarray          # (N_tr, 12, window_steps) upstream sensors
    y_train: np.ndarray          # (N_tr,) {0: High-load/Reject, 1: Reclaimable, 2: High-purity}
    x_test: np.ndarray
    y_test: np.ndarray
    test_cond_s: np.ndarray      # Real measured effluent conductivity COND-S (uS/cm)
    test_flow_in: np.ndarray     # Real measured inflow Q-E (m3/day)
    cond_p33_thr: float          # Training-only purity threshold (uS/cm)
    cond_p66_thr: float          # Training-only high-load threshold (uS/cm)
    total_days: int


def _download_cwru_drive_end(url: str, timeout_s: int = 30) -> np.ndarray:
    resp = requests.get(url, timeout=timeout_s)
    resp.raise_for_status()
    mat = sio.loadmat(io.BytesIO(resp.content))
    key = next(k for k in mat.keys() if "DE_time" in k)
    return mat[key].squeeze().astype(np.float32)


def compute_log_fft_windows(
    signal: np.ndarray,
    window_size: int = 512,
    stride: int = 256,
    fft_bins: int = 256,
) -> np.ndarray:
    """Slice a 1D vibration waveform into Hann-windowed log-magnitude rFFT frames."""
    hann = np.hanning(window_size).astype(np.float32)
    frames = []
    for start in range(0, len(signal) - window_size + 1, stride):
        seg = signal[start : start + window_size] * hann
        mag = np.abs(np.fft.rfft(seg))[:fft_bins] / (window_size / 2.0)
        frames.append(np.log1p(mag * 20.0))
    return np.asarray(frames, dtype=np.float32)


def load_cwru_spectra(cfg: VibrationConfig) -> CwruSpectraSplit:
    """Download real CWRU 12 kHz bearing signals and return normalized train/test spectra."""
    raw = {name: _download_cwru_drive_end(url) for name, url in cfg.cwru_urls.items()}
    norm_all = compute_log_fft_windows(raw["normal_0hp"], cfg.window_size, cfg.stride, cfg.fft_bins)
    n_train = int(len(norm_all) * cfg.train_ratio)
    x_tr_raw, x_te_norm_raw = norm_all[:n_train], norm_all[n_train:]

    k = cfg.fault_windows_per_class
    x_f1 = compute_log_fft_windows(raw["fault_inner_7mil"], cfg.window_size, cfg.stride, cfg.fft_bins)[:k]
    x_f2 = compute_log_fft_windows(raw["fault_ball_7mil"], cfg.window_size, cfg.stride, cfg.fft_bins)[:k]
    x_f3 = compute_log_fft_windows(raw["fault_outer_7mil"], cfg.window_size, cfg.stride, cfg.fft_bins)[:k]

    mu = x_tr_raw.mean(axis=0, keepdims=True)
    sd = x_tr_raw.std(axis=0, keepdims=True) + 1e-6

    x_train_norm = (x_tr_raw - mu) / sd
    x_test_raw = np.concatenate([x_te_norm_raw, x_f1, x_f2, x_f3], axis=0)
    x_test_norm = (x_test_raw - mu) / sd
    y_test = np.concatenate([
        np.zeros(len(x_te_norm_raw), dtype=np.int32),
        np.ones(len(x_f1) + len(x_f2) + len(x_f3), dtype=np.int32),
    ])
    return CwruSpectraSplit(
        x_train_norm=x_train_norm,
        x_test_norm=x_test_norm,
        y_test=y_test,
        x_norm_raw_test=x_te_norm_raw,
        x_inner_raw=x_f1,
        x_outer_raw=x_f3,
    )


def load_secom_chronological(cfg: SecomConfig) -> SecomSplit:
    """Load real UCI SECOM wafer runs with strict chronological split and train-only imputation."""
    resp = requests.get(cfg.dataset_url, timeout=30)
    resp.raise_for_status()
    rows = list(csv.reader(io.StringIO(resp.text)))
    data_rows = rows[1:]
    n_samples = len(data_rows)
    n_raw = len(rows[0]) - 2

    x_all = np.full((n_samples, n_raw), np.nan, dtype=np.float32)
    y_all = np.zeros(n_samples, dtype=np.int32)
    for i, row in enumerate(data_rows):
        for j in range(n_raw):
            cell = row[j + 1].strip()
            if cell:
                try:
                    x_all[i, j] = float(cell)
                except ValueError:
                    pass
        y_all[i] = 1 if int(float(row[-1].strip())) == 1 else 0

    split = int(n_samples * cfg.train_ratio)
    x_tr, y_tr = x_all[:split].copy(), y_all[:split].copy()
    x_te, y_te = x_all[split:].copy(), y_all[split:].copy()

    miss_frac = np.isnan(x_tr).mean(axis=0)
    med_tr = np.nan_to_num(np.nanmedian(x_tr, axis=0), nan=0.0)
    for arr in (x_tr, x_te):
        nan_rows, nan_cols = np.where(np.isnan(arr))
        arr[nan_rows, nan_cols] = med_tr[nan_cols]

    keep = (miss_frac < cfg.max_missing_frac) & (x_tr.std(axis=0) > 1e-6)
    x_tr, x_te = x_tr[:, keep], x_te[:, keep]

    mean_tr = x_tr.mean(axis=0, keepdims=True)
    std_tr = x_tr.std(axis=0, keepdims=True) + 1e-6
    x_tr = np.clip((x_tr - mean_tr) / std_tr, -cfg.clip_zscore, cfg.clip_zscore)
    x_te = np.clip((x_te - mean_tr) / std_tr, -cfg.clip_zscore, cfg.clip_zscore)

    return SecomSplit(
        x_train=x_tr,
        y_train=y_tr,
        x_test=x_te,
        y_test=y_te,
        kept_sensors=int(keep.sum()),
        raw_sensors=n_raw,
    )


def _downsample_to_60(arr: np.ndarray) -> np.ndarray:
    """Average-pool high-rate ZeMA sensor matrices (600 or 6000 cols) cleanly to 60 x 1 Hz."""
    n, cols = arr.shape
    if cols == 60:
        return arr.astype(np.float32)
    step = cols // 60
    return arr[:, : step * 60].reshape(n, 60, step).mean(axis=2).astype(np.float32)


def _read_zema_matrix(zf: zipfile.ZipFile, name: str) -> np.ndarray:
    raw = zf.read(name).decode("utf-8")
    return np.loadtxt(io.StringIO(raw), dtype=np.float32)


def load_zema_hydraulic(cfg: ZemaPumpConfig) -> ZemaHydraulicSplit:
    """Download/cache real UCI ZeMA Hydraulic Pump & Cooling data (2,205 real 60s cycles)."""
    cache_file = Path(cfg.cache_path)
    if cache_file.exists() and cache_file.stat().st_size > 1_000_000:
        logger.info("Loading cached UCI ZeMA dataset from %s", cache_file)
        zip_bytes = cache_file.read_bytes()
    else:
        logger.info("Downloading real UCI ZeMA Hydraulic Systems dataset (~150 MB)...")
        resp = requests.get(cfg.dataset_url, timeout=180)
        resp.raise_for_status()
        zip_bytes = resp.content
        if cache_file.parent.exists():
            cache_file.write_bytes(zip_bytes)

    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        prof = _read_zema_matrix(zf, "profile.txt")
        ts1 = _downsample_to_60(_read_zema_matrix(zf, "TS1.txt"))
        ts2 = _downsample_to_60(_read_zema_matrix(zf, "TS2.txt"))
        eps1_w = _downsample_to_60(_read_zema_matrix(zf, "EPS1.txt"))
        fs1 = _downsample_to_60(_read_zema_matrix(zf, "FS1.txt"))
        ps1 = _downsample_to_60(_read_zema_matrix(zf, "PS1.txt"))
        vs1 = _downsample_to_60(_read_zema_matrix(zf, "VS1.txt"))
        ce = _downsample_to_60(_read_zema_matrix(zf, "CE.txt"))
        cp = _downsample_to_60(_read_zema_matrix(zf, "CP.txt"))

    # Map cooler condition {3, 20, 100} -> {0, 1, 2}; pump leakage already {0, 1, 2}
    cooler_raw = prof[:, 0].astype(np.int32)
    y_cooler = np.where(cooler_raw <= 5, 0, np.where(cooler_raw <= 50, 1, 2)).astype(np.int64)
    y_pump = prof[:, 2].astype(np.int64)

    # Stack 8 real sensor channels: (N, 8, 60)
    x_raw = np.stack([eps1_w / 1000.0, ts1, ts2, fs1, ps1, vs1, ce, cp], axis=1)

    # In-regime chronological split (first 75% of each cooler regime -> train, last 25% -> test)
    # Prevents future leakage while ensuring all 3 real cooler regimes appear in both splits
    tr_idx_list, te_idx_list = [], []
    for cls in (0, 1, 2):
        idx_cls = np.where(y_cooler == cls)[0]
        cut = int(len(idx_cls) * cfg.train_ratio)
        tr_idx_list.append(idx_cls[:cut])
        te_idx_list.append(idx_cls[cut:])
    tr_idx = np.sort(np.concatenate(tr_idx_list))
    te_idx = np.sort(np.concatenate(te_idx_list))

    # Channel-wise standardization strictly on training split
    mu = x_raw[tr_idx].mean(axis=(0, 2), keepdims=True)
    sd = x_raw[tr_idx].std(axis=(0, 2), keepdims=True) + 1e-6
    x_tr = ((x_raw[tr_idx] - mu) / sd).astype(np.float32)
    x_te = ((x_raw[te_idx] - mu) / sd).astype(np.float32)

    return ZemaHydraulicSplit(
        x_train=x_tr,
        y_cooler_train=y_cooler[tr_idx],
        y_pump_train=y_pump[tr_idx],
        x_test=x_te,
        y_cooler_test=y_cooler[te_idx],
        y_pump_test=y_pump[te_idx],
        train_temp_c=ts1[tr_idx].mean(axis=1),
        train_power_kw=(eps1_w[tr_idx] / 1000.0).mean(axis=1),
        train_cool_kw=cp[tr_idx].mean(axis=1),
        train_flow_lpm=fs1[tr_idx].mean(axis=1),
        test_temp_c=ts1[te_idx].mean(axis=1),
        test_power_kw=(eps1_w[te_idx] / 1000.0).mean(axis=1),
        test_cool_kw=cp[te_idx].mean(axis=1),
        test_flow_lpm=fs1[te_idx].mean(axis=1),
        test_cool_eff=ce[te_idx].mean(axis=1),
    )


def load_steel_idle_sequences(cfg: SteelIdleConfig) -> SteelIdleSplit:
    """Load real 1-year UCI Steel Smart Factory logs for 1-hour-ahead load envelope forecasting."""
    resp = requests.get(cfg.dataset_url, timeout=30)
    resp.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        csv_name = next(f for f in zf.namelist() if f.endswith(".csv"))
        rows = list(csv.DictReader(io.StringIO(zf.read(csv_name).decode("utf-8-sig"))))

    n = len(rows)
    usage_kwh = np.array([float(r["Usage_kWh"]) for r in rows], dtype=np.float32)

    # 7 real per-step telemetry & schedule features
    feats = np.zeros((n, 7), dtype=np.float32)
    for i, r in enumerate(rows):
        nsm = float(r["NSM"])
        feats[i] = [
            usage_kwh[i] / 100.0,
            float(r["Lagging_Current_Reactive.Power_kVarh"]) / 50.0,
            float(r["Lagging_Current_Power_Factor"]) / 100.0,
            float(r["CO2(tCO2)"]) * 10.0,
            math.sin(2.0 * math.pi * nsm / 86400.0),
            math.cos(2.0 * math.pi * nsm / 86400.0),
            1.0 if r["WeekStatus"] == "Weekend" else 0.0,
        ]

    # Build chronological 1-hour-ahead (4 x 15-min) sequences across the full 1-year factory log
    # Stride by 2 (every 30 min -> ~17,500 real sequences) for clean non-redundant evaluation
    h = cfg.forecast_horizon_steps
    idx_end = n - h
    x_list = [feats[i - cfg.seq_len : i] for i in range(cfg.seq_len, idx_end, 2)]
    y_list = [usage_kwh[i + h - 1] for i in range(cfg.seq_len, idx_end, 2)]

    x_all = np.asarray(x_list, dtype=np.float32)
    y_all = np.asarray(y_list, dtype=np.float32)
    split = int(len(x_all) * cfg.train_ratio)
    return SteelIdleSplit(
        x_train=x_all[:split],
        y_train=y_all[:split],
        x_test=x_all[split:],
        y_test=y_all[split:],
        total_raw_rows=n,
    )


def load_water_treatment(cfg: WaterPlantConfig) -> WaterPlantSplit:
    """Load real UCI Water Treatment Plant (527 days x 38 sensors) chronologically."""
    resp = requests.get(cfg.dataset_url, timeout=30)
    resp.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        lines = [
            ln.strip()
            for ln in zf.read("water-treatment.data").decode("utf-8", errors="replace").splitlines()
            if ln.strip()
        ]

    mat = []
    for ln in lines:
        parts = ln.split(",")
        if len(parts) < 39:
            continue
        mat.append([np.nan if p.strip() == "?" else float(p.strip()) for p in parts[1:39]])
    arr = np.asarray(mat, dtype=np.float32)
    n_days = len(arr)
    day_split = int(n_days * cfg.train_ratio)

    # Train-only median imputation (zero test leakage)
    med = np.nan_to_num(np.nanmedian(arr[:day_split], axis=0), nan=0.0)
    arr_imp = arr.copy()
    r_nan, c_nan = np.where(np.isnan(arr_imp))
    arr_imp[r_nan, c_nan] = med[c_nan]

    # 12 real upstream & mid-stage water sensors (excluding effluent target cols 23..28)
    # 0=Q-E, 2=PH-E, 3=DBO-E, 4=DQO-E, 5=SS-E, 8=COND-E, 9=PH-P, 11=SS-P, 14=COND-P, 15=PH-D, 17=DQO-D, 21=COND-D
    up_cols = [0, 2, 3, 4, 5, 8, 9, 11, 14, 15, 17, 21]
    cond_s = arr_imp[:, 28]  # Real effluent conductivity (uS/cm)
    dqo_s = arr_imp[:, 24]   # Real effluent chemical oxygen demand (mg/L)
    flow_in = arr_imp[:, 0]  # Real inflow Q-E (m3/day)

    # 3 real physical effluent purity tiers defined strictly from training split quantiles
    cond_p33 = float(np.percentile(cond_s[:day_split], 33.3))
    cond_p66 = float(np.percentile(cond_s[:day_split], 66.7))
    dqo_p80 = float(np.percentile(dqo_s[:day_split], 80.0))

    labels = np.ones(n_days, dtype=np.int64)  # Class 1: Moderate / Reclaimable
    labels[(cond_s < cond_p33) & (dqo_s < dqo_p80)] = 2  # Class 2: High-Purity / Low-Conductivity
    labels[(cond_s >= cond_p66) | (dqo_s >= dqo_p80)] = 0  # Class 0: High-Load / Reject

    # Standardize upstream features using training days only
    x_up = arr_imp[:, up_cols]
    mu = x_up[:day_split].mean(axis=0, keepdims=True)
    sd = x_up[:day_split].std(axis=0, keepdims=True) + 1e-6
    x_norm = np.clip((x_up - mu) / sd, -5.0, 5.0).astype(np.float32)

    w = cfg.window_steps
    # Causal same-day window [t - w + 1 .. t]: upstream inlet/settler sensors (E/P/D) precede effluent (S) on day t
    x_tr = np.stack([x_norm[t - w + 1 : t + 1].T for t in range(w - 1, day_split)], axis=0)
    y_tr = labels[w - 1 : day_split]
    x_te = np.stack([x_norm[t - w + 1 : t + 1].T for t in range(day_split, n_days)], axis=0)
    y_te = labels[day_split:n_days]

    return WaterPlantSplit(
        x_train=x_tr,
        y_train=y_tr,
        x_test=x_te,
        y_test=y_te,
        test_cond_s=cond_s[day_split:n_days],
        test_flow_in=flow_in[day_split:n_days],
        cond_p33_thr=cond_p33,
        cond_p66_thr=cond_p66,
        total_days=n_days,
    )
