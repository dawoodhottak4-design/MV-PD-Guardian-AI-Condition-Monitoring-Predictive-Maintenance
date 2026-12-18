from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional


HUMAN_IN_THE_LOOP_MANDATE: str = (
    "Electrical isolation, switching, and equipment replacement decisions must "
    "remain strictly under qualified utility personnel and approved SOPs."
)


@dataclass
class HealthAssessment:
    asset_id: str
    asset_type: str
    pd_type: str
    estimated_severity_index: float
    pulse_rate_pps: float
    operating_voltage_kv: float
    measured_pdiv_kv: Optional[float]
    measured_pdiv_ratio: Optional[float]
    voltage_stress_factor: float
    risk_score: float
    health_index: int  # 1 (Critical) to 5 (As-New)
    status_label: str
    heuristic_remaining_life_years: float
    life_basis: str
    recommended_sensor: str
    recommended_action: str
    checklist: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)


def _defect_weight(pd_type: str) -> float:
    weights = {
        "Corona": 0.85,
        "Surface": 1.05,
        "Internal": 1.25,
    }
    return weights.get(pd_type.strip().capitalize(), 1.0)


def _age_factor(asset_type: str, age_years: float) -> float:
    base_life = 28.0 if asset_type == "MV Cable" else 25.0
    age = max(0.0, float(age_years))
    return round(1.0 + 0.5 * min(1.5, age / base_life), 3)


def _voltage_stress_factor(
    operating_voltage_kv: float,
    measured_pdiv_kv: Optional[float],
) -> tuple[float, Optional[float], str]:
    """
    Compute stress factor without fabricating a measured PDIV ratio.
    If measured_pdiv_kv is provided, use V_op / PDIV_meas directly.
    Otherwise, use a conservative nominal-voltage context factor marked unmeasured.
    """
    op_kv = max(0.1, float(operating_voltage_kv))
    if measured_pdiv_kv is not None and measured_pdiv_kv > 0:
        ratio = round(op_kv / float(measured_pdiv_kv), 3)
        stress = min(1.6, max(0.5, 0.7 + 0.6 * ratio))
        return round(stress, 3), ratio, "Measured PDIV ratio available"

    # Nominal MV class context only (e.g., 11 kV -> ~1.0, 33 kV -> ~1.18)
    nominal_stress = min(1.35, max(0.9, 0.9 + 0.013 * op_kv))
    return round(nominal_stress, 3), None, "PDIV unmeasured; using nominal voltage context"


def _risk_to_health_index(risk_score: float) -> tuple[int, str]:
    if risk_score >= 85.0:
        return 1, "Critical (Immediate Engineering Review)"
    if risk_score >= 65.0:
        return 2, "Poor (High Risk)"
    if risk_score >= 45.0:
        return 3, "Fair (Moderate Risk)"
    if risk_score >= 25.0:
        return 4, "Good (Low Risk)"
    return 5, "As-New (Nominal)"


def _compute_heuristic_remaining_life(
    asset_type: str,
    age_years: float,
    health_index: int,
) -> tuple[float, str]:
    """
    Heuristic remaining-life estimate (NOT a validated predictive RUL model).
    Combines a fixed service-life baseline with a Health Index upper cap.
    """
    base_life = 28.0 if asset_type == "MV Cable" else 25.0
    age_remaining = max(0.5, base_life - max(0.0, float(age_years)))
    hi_cap = {5: 20.0, 4: 12.0, 3: 6.5, 2: 2.5, 1: 0.6}[int(health_index)]
    estimate = min(age_remaining, hi_cap)
    return round(float(estimate), 1), "Heuristic estimate (age baseline + HI cap; not predictive RUL)"


def assess_asset_health(
    asset_id: str,
    asset_type: str,
    pd_type: str,
    estimated_severity_index: float,
    pulse_rate_pps: float,
    age_years: float,
    operating_voltage_kv: float = 11.0,
    measured_pdiv_kv: Optional[float] = None,
) -> HealthAssessment:
    """Assess MV asset condition using explicit severity, PPS, and optional measured PDIV."""
    q_norm = min(1.0, max(0.0, float(estimated_severity_index) / 100.0))
    p_norm = min(1.0, max(0.0, float(pulse_rate_pps) / 2000.0))

    voltage_stress, pdiv_ratio, pdiv_note = _voltage_stress_factor(
        operating_voltage_kv=operating_voltage_kv,
        measured_pdiv_kv=measured_pdiv_kv,
    )
    s_norm = min(1.0, max(0.0, (voltage_stress - 0.5) / 1.1))

    defect_weight = _defect_weight(pd_type)
    age_factor = _age_factor(asset_type, age_years)

    # Bounded heuristic risk formula (0-100 scale)
    raw_risk = (42.0 * q_norm + 28.0 * p_norm + 30.0 * s_norm) * defect_weight * age_factor
    risk_score = round(min(100.0, max(0.0, raw_risk)), 1)

    health_index, status_label = _risk_to_health_index(risk_score)
    heuristic_rul, life_basis = _compute_heuristic_remaining_life(
        asset_type=asset_type,
        age_years=age_years,
        health_index=health_index,
    )

    if asset_type == "MV Cable":
        sensor = "HFCT (Earthing Conductor) + UHF/Acoustic at Joints & Terminations"
    else:
        sensor = "TEV + UHF Sensor + Ultrasonic Inspection on Busbar/Breaker Bays"

    if health_index <= 2:
        action = "Escalate for outage planning, targeted cable/joint or bay inspection, and spare procurement."
        checklist = [
            "Verify waveform integrity and confirm no EMI/switching artifact before escalation.",
            "Schedule qualified crew inspection and thermal/acoustic cross-check.",
            "Prepare contingency switching plan under approved utility SOPs.",
        ]
    elif health_index == 3:
        action = "Increase monitoring cadence and schedule targeted PD trending."
        checklist = [
            "Repeat HFCT capture across consecutive load cycles.",
            "Log measured PDIV/PDEV if off-line or step-voltage test is available.",
            "Review feeder loading limits with operations.",
        ]
    else:
        action = "Maintain routine periodic PD screening and baseline archiving."
        checklist = [
            "Retain current waveform snapshot as reference baseline.",
            "Verify sensor coupling and grounding continuity during next patrol.",
        ]

    notes = [
        pdiv_note,
        "Severity score is an uncalibrated proxy until IEC 60270 calibration is established.",
        HUMAN_IN_THE_LOOP_MANDATE,
    ]

    return HealthAssessment(
        asset_id=asset_id,
        asset_type=asset_type,
        pd_type=pd_type.strip().capitalize(),
        estimated_severity_index=round(float(estimated_severity_index), 2),
        pulse_rate_pps=round(float(pulse_rate_pps), 2),
        operating_voltage_kv=float(operating_voltage_kv),
        measured_pdiv_kv=measured_pdiv_kv,
        measured_pdiv_ratio=pdiv_ratio,
        voltage_stress_factor=voltage_stress,
        risk_score=risk_score,
        health_index=health_index,
        status_label=status_label,
        heuristic_remaining_life_years=heuristic_rul,
        life_basis=life_basis,
        recommended_sensor=sensor,
        recommended_action=action,
        checklist=checklist,
        notes=notes,
    )
def compute_health_and_maintenance(*args, **kwargs):
    """Backward-compatible wrapper for app.py."""
    return assess_asset_health(*args, **kwargs)
