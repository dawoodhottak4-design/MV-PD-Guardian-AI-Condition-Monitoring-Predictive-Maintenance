from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pywt
from scipy.signal import resample_poly


PULSE_FS_HZ: float = 250e6          # Single-pulse physical generation rate (250 MHz)
DEFAULT_CYCLE_FS_HZ: float = 1.25e6  # 25,000 samples / 0.020 s (50 Hz) = 1.25 MHz
DEFECT_TYPES: Tuple[str, ...] = ("Internal", "Surface", "Corona")


@dataclass
class PulseMetrics:
    pulse_count: int
    duration_s: float
    pulse_rate_pps: float
    peak_amplitude_pu: float
    estimated_severity_index: float
    measured_pdiv_ratio: Optional[float]
    calibration_status: str


def generate_single_pd_pulse(
    defect_type: str = "Internal",
    fs_hz: float = PULSE_FS_HZ,
    duration_s: float = 4.0e-6,
    amplitude_pu: float = 0.08,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate a single synthetic PD pulse on its native high-rate time grid."""
    rng = rng or np.random.default_rng()
    n_samples = max(64, int(round(duration_s * fs_hz)))
    t = np.arange(n_samples, dtype=np.float64) / fs_hz

    defect = defect_type.strip().capitalize()
    if defect == "Corona":
        tau_r, tau_d, f_osc, polarity = 18e-9, 140e-9, 18e6, -1.0
    elif defect == "Surface":
        tau_r, tau_d, f_osc, polarity = 35e-9, 320e-9, 9e6, 1.0
    else:  # Internal
        tau_r, tau_d, f_osc, polarity = 12e-9, 95e-9, 28e6, 1.0

    envelope = polarity * (np.exp(-t / tau_d) - np.exp(-t / tau_r))
    carrier = np.cos(2.0 * np.pi * f_osc * t + rng.uniform(0, 2.0 * np.pi))
    pulse = envelope * (0.65 + 0.35 * carrier)

    peak = np.max(np.abs(pulse))
    if peak > 0:
        pulse = (pulse / peak) * amplitude_pu
    return t, pulse


def resample_pulse_to_grid(
    pulse: np.ndarray,
    src_fs_hz: float,
    dst_fs_hz: float,
) -> np.ndarray:
    """Resample a pulse from src_fs_hz (e.g. 250 MHz) onto dst_fs_hz (e.g. 1.25 MHz)."""
    if len(pulse) == 0 or np.isclose(src_fs_hz, dst_fs_hz):
        return np.asarray(pulse, dtype=np.float64).copy()

    # Rational approximation for anti-aliased polyphase resampling
    ratio = dst_fs_hz / src_fs_hz
    from fractions import Fraction

    frac = Fraction(ratio).limit_denominator(1000)
    up, down = frac.numerator, frac.denominator
    resampled = resample_poly(np.asarray(pulse, dtype=np.float64), up=up, down=down)

    # Preserve physical peak amplitude after resampling
    src_peak = float(np.max(np.abs(pulse)))
    dst_peak = float(np.max(np.abs(resampled)))
    if src_peak > 0 and dst_peak > 0:
        resampled = resampled * (src_peak / dst_peak)
    return resampled


def simulate_power_cycle_waveform(
    defect_type: str = "Internal",
    grid_freq_hz: float = 50.0,
    cycles: int = 1,
    samples_per_cycle: int = 25_000,
    noise_std_pu: float = 0.002,
    voltage_kv: float = 11.0,
    pulse_fs_hz: float = PULSE_FS_HZ,
    seed: Optional[int] = None,
) -> pd.DataFrame:
    """Simulate an AC power-cycle HFCT waveform with properly resampled PD pulses."""
    rng = np.random.default_rng(seed)
    cycle_period_s = 1.0 / max(grid_freq_hz, 1e-6)
    total_samples = max(100, int(cycles * samples_per_cycle))
    cycle_fs_hz = samples_per_cycle / cycle_period_s

    t_s = np.arange(total_samples, dtype=np.float64) / cycle_fs_hz
    phase_deg = (t_s * grid_freq_hz * 360.0) % 360.0
    v_peak_kv = voltage_kv * np.sqrt(2.0)
    voltage_kv_wave = v_peak_kv * np.sin(np.deg2rad(phase_deg))

    hfct = rng.normal(0.0, noise_std_pu, size=total_samples)

    defect = defect_type.strip().capitalize()
    pulse_count_target = {"Internal": 12, "Surface": 8, "Corona": 10}.get(defect, 8)

    for _ in range(pulse_count_target):
        if defect == "Corona":
            # Clustered near negative and positive voltage peaks
            center_deg = rng.choice([90.0, 270.0]) + rng.normal(0.0, 14.0)
        elif defect == "Surface":
            center_deg = rng.choice([55.0, 235.0]) + rng.uniform(-25.0, 25.0)
        else:
            center_deg = rng.choice([40.0, 220.0]) + rng.uniform(-30.0, 30.0)

        center_deg = center_deg % 360.0
        amp_pu = float(rng.uniform(0.035, 0.12))
        _, raw_pulse = generate_single_pd_pulse(
            defect_type=defect,
            fs_hz=pulse_fs_hz,
            duration_s=4.0e-6,
            amplitude_pu=amp_pu,
            rng=rng,
        )
        aligned_pulse = resample_pulse_to_grid(
            pulse=raw_pulse,
            src_fs_hz=pulse_fs_hz,
            dst_fs_hz=cycle_fs_hz,
        )

        # Place pulse at matching phase index inside the waveform
        phase_diff = np.abs(((phase_deg - center_deg + 180.0) % 360.0) - 180.0)
        idx = int(np.argmin(phase_diff))
        end_idx = min(total_samples, idx + len(aligned_pulse))
        hfct[idx:end_idx] += aligned_pulse[: end_idx - idx]

    return pd.DataFrame(
        {
            "time_ms": t_s * 1e3,
            "phase_deg": phase_deg,
            "voltage_kv": voltage_kv_wave,
            "hfct_signal": hfct,
        }
    )


def segment_pd_pulses(
    hfct_signal: np.ndarray,
    threshold_pu: float = 0.025,
    min_separation_samples: int = 200,
) -> List[int]:
    """Detect pulse onset indices above threshold without double-counting the same pulse."""
    sig = np.abs(np.asarray(hfct_signal, dtype=np.float64))
    indices: List[int] = []
    last_idx = -min_separation_samples

    for i, val in enumerate(sig):
        if val >= threshold_pu and (i - last_idx) >= min_separation_samples:
            indices.append(i)
            last_idx = i
    return indices


def compute_pulse_rate_pps(pulse_count: int, duration_s: float) -> float:
    """Compute pulses per second strictly from observation duration (no grid_freq factor)."""
    if duration_s <= 0:
        return 0.0
    return float(pulse_count) / float(duration_s)


def compute_estimated_severity_index(
    peak_amplitude_pu: float,
    pulse_rate_pps: float,
    calibration_factor: Optional[float] = None,
) -> Tuple[float, str]:
    """
    Uncalibrated severity proxy until IEC 60270 reference-pulse, transfer impedance,
    and bandwidth calibration are established.
    """
    # Bounded dimensionless index (0-100 scale) for comparative trending only
    amp_term = min(1.0, max(0.0, peak_amplitude_pu / 0.15))
    rate_term = min(1.0, max(0.0, pulse_rate_pps / 2000.0))
    severity_index = 100.0 * (0.65 * amp_term + 0.35 * rate_term)

    if calibration_factor is not None and calibration_factor > 0:
        severity_index *= float(calibration_factor)
        status = "User-Scaled Proxy (Not IEC 60270 Calibrated)"
    else:
        status = "Uncalibrated Proxy (Estimated Signal Severity Index)"

    return round(float(severity_index), 2), status


def compute_measured_pdiv_ratio(
    operating_voltage_kv: Optional[float],
    measured_pdiv_kv: Optional[float],
) -> Optional[float]:
    """Compute PDIV ratio only when both operating and measured PDIV voltages exist."""
    if operating_voltage_kv is None or measured_pdiv_kv is None:
        return None
    if measured_pdiv_kv <= 0:
        return None
    return round(float(operating_voltage_kv) / float(measured_pdiv_kv), 3)


def extract_dwt_features(
    hfct_signal: np.ndarray,
    wavelet: str = "sym7",
    level: int = 4,
) -> Dict[str, float]:
    """Extract 4-level Symlet DWT statistical features from an HFCT waveform."""
    sig = np.asarray(hfct_signal, dtype=np.float64)
    coeffs = pywt.wavedec(sig, wavelet=wavelet, level=level)
    names = ["cA4", "cD4", "cD3", "cD2", "cD1"][: len(coeffs)]

    features: Dict[str, float] = {}
    for name, arr in zip(names, coeffs):
        arr = np.asarray(arr, dtype=np.float64)
        mean_val = float(np.mean(arr))
        std_val = float(np.std(arr))
        centered = arr - mean_val
        denom = (std_val ** 3) + 1e-12
        skew_val = float(np.mean(centered ** 3) / denom)
        kurt_val = float(np.mean((centered ** 4) / ((std_val ** 4) + 1e-12)))

        features[f"{name}_mean"] = mean_val
        features[f"{name}_std"] = std_val
        features[f"{name}_skew"] = skew_val
        features[f"{name}_kurt"] = kurt_val
    return features


def evaluate_waveform_metrics(
    df_wave: pd.DataFrame,
    threshold_pu: float = 0.025,
    operating_voltage_kv: Optional[float] = None,
    measured_pdiv_kv: Optional[float] = None,
    calibration_factor: Optional[float] = None,
) -> PulseMetrics:
    """Compute waveform-level metrics with honest metrology boundaries."""
    hfct = df_wave["hfct_signal"].to_numpy(dtype=np.float64)
    if "time_ms" in df_wave.columns and len(df_wave) > 1:
        duration_s = max(1e-9, float((df_wave["time_ms"].iloc[-1] - df_wave["time_ms"].iloc[0]) / 1e3))
    else:
        duration_s = 0.020

    pulse_indices = segment_pd_pulses(hfct, threshold_pu=threshold_pu)
    pulse_count = len(pulse_indices)
    pulse_rate_pps = compute_pulse_rate_pps(pulse_count, duration_s)
    peak_amp = float(np.max(np.abs(hfct))) if len(hfct) else 0.0

    severity_idx, cal_status = compute_estimated_severity_index(
        peak_amplitude_pu=peak_amp,
        pulse_rate_pps=pulse_rate_pps,
        calibration_factor=calibration_factor,
    )
    pdiv_ratio = compute_measured_pdiv_ratio(
        operating_voltage_kv=operating_voltage_kv,
        measured_pdiv_kv=measured_pdiv_kv,
    )

    return PulseMetrics(
        pulse_count=pulse_count,
        duration_s=round(duration_s, 6),
        pulse_rate_pps=round(pulse_rate_pps, 2),
        peak_amplitude_pu=round(peak_amp, 5),
        estimated_severity_index=severity_idx,
        measured_pdiv_ratio=pdiv_ratio,
        calibration_status=cal_status,
    )
# Backward-compatible exports for app.py and ml_pipeline.py
FEATURE_NAMES: List[str] = [
    f"{band}_{stat}"
    for band in ("cA4", "cD4", "cD3", "cD2", "cD1")
    for stat in ("mean", "std", "skew", "kurt")
]


def generate_power_cycle_waveform(
    defect_type: str = "Internal",
    grid_freq_hz: float = 50.0,
    cycles: int = 1,
    samples_per_cycle: int = 25_000,
    noise_std_pu: float = 0.002,
    voltage_kv: float = 11.0,
    pulse_fs_hz: float = PULSE_FS_HZ,
    seed: Optional[int] = None,
) -> pd.DataFrame:
    """Backward-compatible wrapper around simulate_power_cycle_waveform."""
    return simulate_power_cycle_waveform(
        defect_type=defect_type,
        grid_freq_hz=grid_freq_hz,
        cycles=cycles,
        samples_per_cycle=samples_per_cycle,
        noise_std_pu=noise_std_pu,
        voltage_kv=voltage_kv,
        pulse_fs_hz=pulse_fs_hz,
        seed=seed,
    )
FEATURE_NAMES: List[str] = [
    f"{band}_{stat}"
    for band in ("cA4", "cD4", "cD3", "cD2", "cD1")
    for stat in ("mean", "std", "skew", "kurt")
]


def generate_power_cycle_waveform(
    defect_type: str = "Internal",
    grid_freq_hz: float = 50.0,
    cycles: int = 1,
    samples_per_cycle: int = 25_000,
    noise_std_pu: float = 0.002,
    voltage_kv: float = 11.0,
    pulse_fs_hz: float = PULSE_FS_HZ,
    seed: Optional[int] = None,
) -> pd.DataFrame:
    """Backward-compatible wrapper for app.py."""
    return simulate_power_cycle_waveform(
        defect_type=defect_type,
        grid_freq_hz=grid_freq_hz,
        cycles=cycles,
        samples_per_cycle=samples_per_cycle,
        noise_std_pu=noise_std_pu,
        voltage_kv=voltage_kv,
        pulse_fs_hz=pulse_fs_hz,
        seed=seed,
    )


def decompose_and_extract_features(
    hfct_signal: np.ndarray,
    wavelet: str = "sym7",
    level: int = 4,
):
    """Return (coeffs, features_dict) for compatibility with app.py."""
    sig = np.asarray(hfct_signal, dtype=np.float64)
    coeffs = pywt.wavedec(sig, wavelet=wavelet, level=level)
    features = extract_dwt_features(sig, wavelet=wavelet, level=level)
    return coeffs, features


def build_benchmark_dataset(
    pulses_per_class: int = 60,
    wavelet: str = "sym7",
    fs_hz: float = PULSE_FS_HZ,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate labeled synthetic pulse DWT feature rows for benchmarking."""
    rng = np.random.default_rng(seed)
    rows = []

    for label in DEFECT_TYPES:
        for _ in range(int(pulses_per_class)):
            amp_pu = float(rng.uniform(0.035, 0.14))
            _, pulse = generate_single_pd_pulse(
                defect_type=label,
                fs_hz=fs_hz,
                duration_s=4.0e-6,
                amplitude_pu=amp_pu,
                rng=rng,
            )
            feats = extract_dwt_features(pulse, wavelet=wavelet, level=4)
            feats["label"] = label
            rows.append(feats)

    return pd.DataFrame(rows)
def compute_health_and_maintenance(*args, **kwargs):
    """Backward-compatible wrapper for app.py."""
    return assess_asset_health(*args, **kwargs)
