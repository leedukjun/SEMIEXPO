"""Typed configuration objects for 100%-real public industrial & fab AI modules."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class VibrationConfig:
    """Module 1A: Real CWRU 12 kHz bearing vibration benchmark."""

    sample_rate_hz: int = 12_000
    window_size: int = 512
    stride: int = 256
    fft_bins: int = 256
    train_ratio: float = 0.70
    epochs: int = 80
    batch_size: int = 64
    lr: float = 2.5e-3
    weight_decay: float = 1e-4
    sigma_multiplier: float = 3.0
    fault_windows_per_class: int = 120
    cwru_urls: dict[str, str] = field(
        default_factory=lambda: {
            "normal_0hp": "https://engineering.case.edu/sites/default/files/97.mat",
            "fault_inner_7mil": "https://engineering.case.edu/sites/default/files/105.mat",
            "fault_ball_7mil": "https://engineering.case.edu/sites/default/files/118.mat",
            "fault_outer_7mil": "https://engineering.case.edu/sites/default/files/130.mat",
        }
    )


@dataclass(frozen=True)
class SecomConfig:
    """Module 1B: Real UCI SECOM semiconductor wafer fab benchmark."""

    dataset_url: str = (
        "https://raw.githubusercontent.com/sharmaroshan/"
        "SECOM-Detecting-Defected-Items/master/uci-secom.csv"
    )
    train_ratio: float = 0.70
    max_missing_frac: float = 0.35
    clip_zscore: float = 6.0
    top_k_sensors: int = 60
    dae_epochs: int = 70
    mlp_epochs: int = 55
    batch_size: int = 64


@dataclass(frozen=True)
class ZemaPumpConfig:
    """Module 2: Real UCI ZeMA Hydraulic Pump & Cooling System (DOI: 10.24432/C5CW21)."""

    dataset_url: str = (
        "https://archive.ics.uci.edu/static/public/447/"
        "condition+monitoring+of+hydraulic+systems.zip"
    )
    cache_path: str = "/root/.cache/huggingface/uci_zema_hydraulic.zip"
    train_ratio: float = 0.75
    cnn_epochs: int = 35
    cnn_batch_size: int = 64
    cnn_lr: float = 2.5e-3
    # Offline CQL + CBF thermal guard evaluated on real ZeMA pump/cooler cycles
    cql_epochs: int = 45
    cql_batch_size: int = 256
    cql_lr: float = 3e-3
    cql_alpha: float = 0.50
    discount_gamma: float = 0.90
    max_power_cut: float = 0.35
    cbf_decay: float = 0.55
    cbf_margin_c: float = 0.35
    temp_guard_c: float = 35.0


@dataclass(frozen=True)
class SteelIdleConfig:
    """Module 3A: Real UCI Steel Smart Factory 1-Year Energy Log (DOI: 10.24432/C52G8C)."""

    dataset_url: str = (
        "https://archive.ics.uci.edu/static/public/851/"
        "steel+industry+energy+consumption.zip"
    )
    seq_len: int = 8
    forecast_horizon_steps: int = 4   # 4 x 15 min = 1-hour-ahead factory load forecast
    train_ratio: float = 0.75
    hidden_dim: int = 32
    quantile_q: float = 0.90          # Safe 90th-percentile upper-bound load envelope
    surge_margin_kwh: float = 15.0    # Severe ramp-up miss threshold (>15 kWh underpredicted)
    epochs: int = 40
    batch_size: int = 256
    lr: float = 3e-3


@dataclass(frozen=True)
class WaterPlantConfig:
    """Module 3B: Real UCI Water Treatment Plant Sensors (DOI: 10.24432/C5G88B)."""

    dataset_url: str = (
        "https://archive.ics.uci.edu/static/public/106/"
        "water+treatment+plant.zip"
    )
    window_steps: int = 3
    train_ratio: float = 0.75
    dirty_class_weight: float = 4.0
    despike_drop_ratio: float = 0.45
    despike_min_us_cm: float = 400.0
    epochs: int = 75
    batch_size: int = 32
    lr: float = 2.5e-3


@dataclass(frozen=True)
class RagConfig:
    """Module 4: Air-gapped Hybrid RAG + Qwen2.5-7B-Instruct on real TSMC 2025 PDF."""

    embedder_id: str = "sentence-transformers/all-MiniLM-L6-v2"
    llm_id: str = "Qwen/Qwen2.5-7B-Instruct"
    dense_weight: float = 0.80
    lexical_weight: float = 0.20
    top_k: int = 5
    max_new_tokens: int = 550
