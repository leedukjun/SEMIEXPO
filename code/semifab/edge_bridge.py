"""Vendor-neutral sensor preprocessing, closed-form CBF thermal clamp, and spike despiker.

Bridges proposed industrial field sensors (ADXL1002/355, PT100, MKS 925, Keyence FD-Q20C,
inline conductivity/resistivity) to PyTorch models on an air-gapped OT server (SEMI E187),
emitting only bounded advisory signals (Advisory-Only & Fail-Rich).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SensorTelemetry:
    pump_temp_c: float
    foreline_torr: float
    tool_idle: bool
    water_flow_lpm: float
    water_conductivity_us_cm: float
    recipe_id: int


@dataclass(frozen=True)
class AdvisoryOutput:
    heartbeat: int
    allow_eco_mode: int
    pred_idle_min: float
    target_vfd_hz: float
    water_tier: int
    sensor_glitch: int

    def to_bounded_dict(self) -> dict[str, float | int]:
        """Serialize advisory signals with strict physical bounds for any plant gateway."""
        return {
            "heartbeat": int(self.heartbeat & 1),
            "allow_eco_mode": 1 if self.allow_eco_mode else 0,
            "pred_idle_min": round(max(0.0, self.pred_idle_min), 2),
            "target_vfd_hz": round(min(max(self.target_vfd_hz, 30.0), 50.0), 2),
            "water_tier": int(min(max(self.water_tier, 0), 2)),
            "sensor_glitch": 1 if self.sensor_glitch else 0,
        }


def scale_4_20ma_to_engineering(
    current_ma: float,
    eng_min: float,
    eng_max: float,
) -> float:
    """Convert raw industrial 4-20 mA loop current into physical engineering units."""
    if current_ma < 3.6:
        raise ValueError(f"Open-loop / sensor wire break detected ({current_ma:.2f} mA < 3.6 mA)")
    frac = min(max((current_ma - 4.0) / 16.0, 0.0), 1.0)
    return eng_min + frac * (eng_max - eng_min)


def apply_cbf_thermal_clamp(
    proposed_cut: float,
    temp_c: float,
    t_guard_c: float,
    base_next_temp_c: float,
    cooling_slope_c: float,
    cbf_decay: float = 0.55,
    cbf_margin_c: float = 0.35,
    max_cut: float = 0.35,
) -> float:
    """Closed-form discrete-time CBF clamp keeping T_{t+1} = base_next - slope*a >= T_guard."""
    t_min_next = t_guard_c + cbf_decay * max(0.0, temp_c - t_guard_c) + cbf_margin_c
    if cooling_slope_c <= 1e-6:
        return 0.0
    max_safe_cut = max(0.0, (base_next_temp_c - t_min_next) / cooling_slope_c)
    return float(min(max(proposed_cut, 0.0), min(max_cut, max_safe_cut)))


def power_cut_to_vfd_hz(power_cut_frac: float, min_hz: float = 30.0, max_hz: float = 50.0) -> float:
    """Map pump power reduction fraction conservatively into VFD frequency setpoint."""
    cut = min(max(power_cut_frac, 0.0), 0.55)
    return float(max(min_hz, max_hz * (1.0 - 0.72 * cut)))


class ConductivityDespiker:
    """Sample-and-hold physics guard rejecting sudden probe/bubble conductivity dropouts."""

    def __init__(self, drop_ratio: float = 0.45, min_valid_us_cm: float = 400.0) -> None:
        self.drop_ratio = drop_ratio
        self.min_valid_us_cm = min_valid_us_cm
        self._initialized: bool = False
        self._last_valid: float = 1400.0

    def reset(self) -> None:
        self._initialized = False

    def step(self, raw_cond_us_cm: float) -> tuple[bool, float]:
        """Filter one real water conductivity reading; return (is_glitch, clean_value)."""
        if not self._initialized:
            if raw_cond_us_cm < self.min_valid_us_cm:
                return True, self._last_valid
            self._last_valid = raw_cond_us_cm
            self._initialized = True
            return False, self._last_valid

        drop_frac = (self._last_valid - raw_cond_us_cm) / max(self._last_valid, 1.0)
        is_glitch = (raw_cond_us_cm < self.min_valid_us_cm) or (drop_frac > self.drop_ratio)
        if is_glitch:
            return True, self._last_valid

        self._last_valid = raw_cond_us_cm
        return False, raw_cond_us_cm
