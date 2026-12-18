import io
import numpy as np
import pandas as pd
from core.signal_processing import generate_power_cycle_waveform


def build_sample_csv_bytes(
    pd_type: str = "Internal",
    freq_hz: float = 50.0,
    n_points: int = 8000,
    seed: int = 101,
) -> bytes:
    """
    Generates a sample CSV file representing an oscilloscope / DAQ capture
    with columns: time_ms, voltage_kv, hfct_signal.
    """
    try:
        wave = generate_power_cycle_waveform(
            defect_type=pd_type,
            grid_freq_hz=freq_hz,
            cycles=1,
            samples_per_cycle=n_points,
            noise_std_pu=0.0025,
            voltage_kv=13.5,
            seed=seed,
        )
    except TypeError:
        wave = generate_power_cycle_waveform(
            pd_type=pd_type,
            freq_hz=freq_hz,
            n_points=n_points,
            applied_kv=13.5,
            noise_level=0.0025,
            seed=seed,
        )

    if isinstance(wave, tuple) and len(wave) == 3:
        t_ms, v_kv, hfct = wave
    else:
        t_ms = wave["time_ms"].to_numpy()
        v_kv = wave["voltage_kv"].to_numpy()
        hfct = wave["hfct_signal"].to_numpy()

    df = pd.DataFrame(
        {
            "time_ms": np.round(t_ms, 6),
            "voltage_kv": np.round(v_kv, 4),
            "hfct_signal": np.round(hfct, 6),
        }
    )
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")
