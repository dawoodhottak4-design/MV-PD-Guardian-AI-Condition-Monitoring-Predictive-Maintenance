import numpy as np
import pandas as pd
import pywt
from scipy.stats import skew, kurtosis
from typing import Tuple, List, Dict

FEATURE_NAMES = [
    "Mean (cD1)", "Std Dev (cD1)", "Skewness (cD1)", "Kurtosis (cD1)",
    "Mean (cD2)", "Std Dev (cD2)", "Skewness (cD2)", "Kurtosis (cD2)",
    "Mean (cD3)", "Std Dev (cD3)", "Skewness (cD3)", "Kurtosis (cD3)",
    "Mean (cD4)", "Std Dev (cD4)", "Skewness (cD4)", "Kurtosis (cD4)",
    "Mean (cA4)", "Std Dev (cA4)", "Skewness (cA4)", "Kurtosis (cA4)",
]


def generate_single_pd_pulse(
    pd_type: str,
    n_samples: int = 1000,
    fs_mhz: float = 250.0,
    noise_level: float = 0.0025,
    rng: np.random.Generator = None
) -> np.ndarray:
    """
    Physics-informed single PD pulse generator modeled after HFCT measurements
    (Aalto, Vaasa, and Manitoba HV lab setups in Haresh Kumar, 2026).
    - Corona: Fast rise time, sharp high-frequency damped oscillation, unipolar/asymmetric spike.
    - Surface: Moderate rise time, broader multi-frequency oscillation along dielectric surface.
    - Internal: Cavity/void discharge with double-exponential + resonant ringing & higher energy tail.
    """
    if rng is None:
        rng = np.random.default_rng()

    t = np.arange(n_samples) / (fs_mhz * 1e6)
    pulse = np.zeros(n_samples)
    t0_idx = int(0.08 * n_samples) + rng.integers(-10, 15)
    t_active = np.maximum(0.0, t - t[t0_idx])
    mask = np.arange(n_samples) >= t0_idx

    if pd_type == "Corona":
        amp = rng.uniform(0.018, 0.042)
        tau1 = rng.uniform(0.04e-6, 0.08e-6)
        tau2 = rng.uniform(0.22e-6, 0.38e-6)
        f_osc = rng.uniform(18e6, 28e6)
        env = (np.exp(-t_active / tau2) - np.exp(-t_active / tau1))
        wave = amp * env * np.cos(2 * np.pi * f_osc * t_active)
    elif pd_type == "Surface":
        amp = rng.uniform(0.032, 0.075)
        tau1 = rng.uniform(0.09e-6, 0.16e-6)
        tau2 = rng.uniform(0.55e-6, 0.90e-6)
        f_osc1 = rng.uniform(8e6, 14e6)
        f_osc2 = rng.uniform(2.5e6, 5.0e6)
        env = (np.exp(-t_active / tau2) - np.exp(-t_active / tau1))
        wave = amp * env * (0.75 * np.sin(2 * np.pi * f_osc1 * t_active) + 0.35 * np.cos(2 * np.pi * f_osc2 * t_active))
    elif pd_type == "Internal":
        amp = rng.uniform(0.045, 0.110)
        tau1 = rng.uniform(0.14e-6, 0.25e-6)
        tau2 = rng.uniform(0.85e-6, 1.40e-6)
        f_osc1 = rng.uniform(4.5e6, 8.5e6)
        f_osc2 = rng.uniform(14e6, 21e6)
        env = (np.exp(-t_active / tau2) - np.exp(-t_active / tau1))
        wave = amp * env * (0.85 * np.sin(2 * np.pi * f_osc1 * t_active + 0.3) + 0.30 * np.sin(2 * np.pi * f_osc2 * t_active))
    else:
        raise ValueError(f"Unknown PD type: {pd_type}")

    pulse[mask] = wave[mask]
    white_noise = rng.normal(0, noise_level, size=n_samples)
    sin_noise = (noise_level * 0.4) * np.sin(2 * np.pi * 1.2e6 * t + rng.uniform(0, 2 * np.pi))
    return pulse + white_noise + sin_noise


def generate_power_cycle_waveform(
    pd_type: str,
    freq_hz: float = 50.0,
    n_points: int = 25000,
    applied_kv: float = 13.5,
    noise_level: float = 0.0025,
    seed: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Simulates a full 20 ms (50 Hz) or 16.67 ms (60 Hz) power cycle with phase-resolved
    PD pulse bursts matching PRPD physics from Chapter 3:
    - Corona: Concentrated near negative peak (~270 deg) or positive peak (~90 deg).
    - Surface: Concentrated in 1st quadrant (0-90 deg) and 3rd quadrant (180-270 deg), asymmetrical.
    - Internal: Symmetrical across rising/falling flanks of both positive & negative half-cycles.
    """
    rng = np.random.default_rng(seed)
    period = 1.0 / freq_hz
    t = np.linspace(0, period, n_points)
    phase_deg = (t / period) * 360.0
    v_applied = applied_kv * np.sin(np.deg2rad(phase_deg))
    hfct_signal = rng.normal(0, noise_level, size=n_points)

    if pd_type == "Corona":
        centers = rng.uniform(252, 288, size=18)
    elif pd_type == "Surface":
        q1 = rng.uniform(20, 85, size=8)
        q3 = rng.uniform(195, 265, size=16)
        centers = np.concatenate([q1, q3])
    else:  # Internal
        pos = rng.uniform(25, 115, size=14)
        neg = rng.uniform(205, 295, size=14)
        centers = np.concatenate([pos, neg])

    pulse_len = 400
    for deg in centers:
        idx = int((deg / 360.0) * (n_points - pulse_len - 10))
        idx = max(10, min(idx, n_points - pulse_len - 1))
        sub_pulse = generate_single_pd_pulse(pd_type, n_samples=pulse_len, noise_level=0.0, rng=rng)
        hfct_signal[idx:idx + pulse_len] += sub_pulse

    return t * 1000.0, v_applied, hfct_signal


def segment_pd_pulses(
    signal: np.ndarray,
    threshold: float = 0.015,
    window_width: int = 1000,
    pre_trigger: int = 50
) -> List[np.ndarray]:
    """
    Threshold-based segmentation algorithm (Publication III, Chapter 4.1.2):
    Extracts fixed-length pulse windows starting `pre_trigger` samples before peak threshold crossings,
    enforcing dead-time equal to `window_width` to avoid duplicate extraction of the same oscillatory pulse.
    """
    pulses = []
    n = len(signal)
    i = pre_trigger
    abs_sig = np.abs(signal)
    while i < n - (window_width - pre_trigger):
        if abs_sig[i] >= threshold:
            lookahead = min(i + 40, n - (window_width - pre_trigger))
            peak_idx = i + int(np.argmax(abs_sig[i:lookahead]))
            start = max(0, peak_idx - pre_trigger)
            end = start + window_width
            if end <= n:
                pulses.append(signal[start:end].copy())
                i = end
                continue
        i += 1
    return pulses


def decompose_and_extract_features(
    pulse: np.ndarray,
    wavelet_name: str = "sym7",
    level: int = 4
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """
    4-level Discrete Wavelet Transform (DWT) using Symlet wavelets (sym7 / sym9)
    extracting [cD1, cD2, cD3, cD4, cA4] and 4 statistical parameters per sub-band
    (Mean, Standard Deviation, Skewness, Kurtosis) -> 20 features total (Table 2, p. 45).
    """
    max_possible = pywt.dwt_max_level(len(pulse), pywt.Wavelet(wavelet_name).dec_len)
    use_level = min(level, max(1, max_possible))
    coeffs = pywt.wavedec(pulse, wavelet_name, level=use_level)
    cA4 = coeffs[0]
    cD4 = coeffs[1] if len(coeffs) > 1 else cA4
    cD3 = coeffs[2] if len(coeffs) > 2 else cA4
    cD2 = coeffs[3] if len(coeffs) > 3 else cA4
    cD1 = coeffs[4] if len(coeffs) > 4 else cA4

    ordered_bands = {
        "cD1": cD1,
        "cD2": cD2,
        "cD3": cD3,
        "cD4": cD4,
        "cA4": cA4,
    }

    feats = []
    for band_name in ["cD1", "cD2", "cD3", "cD4", "cA4"]:
        arr = ordered_bands[band_name]
        m = float(np.mean(arr))
        s = float(np.std(arr) + 1e-12)
        sk = float(skew(arr, bias=False)) if len(arr) > 3 else 0.0
        ku = float(kurtosis(arr, bias=False)) if len(arr) > 3 else 0.0
        feats.extend([
            0.0 if not np.isfinite(m) else m,
            0.0 if not np.isfinite(s) else s,
            0.0 if not np.isfinite(sk) else sk,
            0.0 if not np.isfinite(ku) else ku,
        ])

    return np.array(feats, dtype=np.float64), ordered_bands


def augment_imbalanced_pulses(
    pulses_by_class: Dict[str, List[np.ndarray]],
    seed: int = 42
) -> Dict[str, List[np.ndarray]]:
    """
    Domain-specific data augmentation for imbalanced PD datasets (Publication VII, Section 4.1.3):
    Applies Gaussian noise, amplitude scaling, and time jitter to balance minority classes
    to match the majority class count while preserving physical pulse characteristics.
    """
    rng = np.random.default_rng(seed)
    max_count = max(len(v) for v in pulses_by_class.values())
    balanced = {}
    for cls_name, plist in pulses_by_class.items():
        new_list = list(plist)
        if len(new_list) == 0:
            balanced[cls_name] = new_list
            continue
        while len(new_list) < max_count:
            base = plist[rng.integers(0, len(plist))]
            scale = rng.uniform(0.88, 1.12)
            shift = rng.integers(-12, 13)
            jittered = np.roll(base * scale, shift)
            noise_std = np.std(base) * rng.uniform(0.03, 0.08)
            augmented = jittered + rng.normal(0, noise_std, size=len(base))
            new_list.append(augmented)
        balanced[cls_name] = new_list
    return balanced


def build_benchmark_dataset(
    n_corona: int = 120,
    n_surface: int = 120,
    n_internal: int = 120,
    wavelet_name: str = "sym7",
    noise_level: float = 0.0025,
    apply_augmentation: bool = False,
    seed: int = 42
) -> Tuple[pd.DataFrame, np.ndarray]:
    """
    Builds a full 20-feature tabular dataset across Corona, Surface, and Internal PD classes.
    Supports both balanced (Publication II) and imbalanced + augmented (Publication VII) regimes.
    """
    rng = np.random.default_rng(seed)
    counts = {"Corona": n_corona, "Surface": n_surface, "Internal": n_internal}
    pulses_by_class = {
        cls_name: [
            generate_single_pd_pulse(cls_name, n_samples=1000, noise_level=noise_level, rng=rng)
            for _ in range(cnt)
        ]
        for cls_name, cnt in counts.items()
    }

    if apply_augmentation:
        pulses_by_class = augment_imbalanced_pulses(pulses_by_class, seed=seed)

    rows = []
    labels = []
    for cls_name in ["Corona", "Surface", "Internal"]:
        for p in pulses_by_class[cls_name]:
            feat_vec, _ = decompose_and_extract_features(p, wavelet_name=wavelet_name, level=4)
            rows.append(feat_vec)
            labels.append(cls_name)

    df = pd.DataFrame(rows, columns=FEATURE_NAMES)
    df["PD_Class"] = labels
    return df, np.array(labels)
```[cite: 140]

Jab yeh commit ho jaye to batayein—main aapko agli file **`core/ml_pipeline.py`** ka code de deta hoon[cite: 133, 139].
