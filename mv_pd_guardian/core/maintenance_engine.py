from typing import Dict, Any, Tuple


HEALTH_LABELS = {
    5: ("Very Good (As-New)", "#10B981"),
    4: ("Good (Minor Activity)", "#38BDF8"),
    3: ("Fair (Degrading)", "#F59E0B"),
    2: ("Poor (High Risk)", "#F97316"),
    1: ("Very Poor (Critical)", "#EF4444"),
}


def compute_health_and_maintenance(
    asset_type: str,
    pd_type: str,
    apparent_charge_pc: float,
    pulse_rate_pps: float,
    pdiv_ratio: float,
    install_year: int,
    voltage_kv: float,
    current_year: int = 2026
) -> Dict[str, Any]:
    """
    Asset-specific Condition Monitoring & Predictive Maintenance (PdM) engine
    modeled on Chapter 5 (Figure 5.1 & 5.2) of Haresh Kumar (2026):
    - MV Underground Cables: focuses on void ionization, electrical treeing, water/moisture
      in joints/terminations, and cable/joint replacement planning.
    - MV Metal-Clad Switchgear: focuses on bus-bar/bushing insulation degradation,
      surface tracking/contamination, compartment environment/heaters, and bay/bushing actions.
    """
    age_years = max(0, current_year - install_year)

    # Severity score (0 to 100) from PD physics + PDIV proximity
    q_norm = min(1.0, apparent_charge_pc / 500.0)
    rate_norm = min(1.0, pulse_rate_pps / 600.0)
    pdiv_stress = min(1.0, max(0.0, (pdiv_ratio - 0.85) / 1.15))

    type_weight = {
        "Internal": 1.18,  # Void / cavity discharges accelerate breakdown aggressively
        "Surface": 1.05,   # Creeping/tracking along interfaces
        "Corona": 0.78,    # Point/air discharge; less immediate bulk breakdown unless severe
    }.get(pd_type, 1.0)

    age_factor = min(1.25, 0.85 + 0.015 * age_years)
    raw_risk = (42.0 * q_norm + 28.0 * rate_norm + 30.0 * pdiv_stress) * type_weight * age_factor
    risk_score = float(min(100.0, max(0.0, raw_risk)))

    # Map risk_score -> Health Index (5 = best, 1 = worst)
    if risk_score < 15.0:
        health_index = 5
    elif risk_score < 32.0:
        health_index = 4
    elif risk_score < 52.0:
        health_index = 3
    elif risk_score < 74.0:
        health_index = 2
    else:
        health_index = 1

    # Estimate Remaining Useful Life (RUL in years)
    base_life = 28.0 if asset_type == "MV Cable" else 25.0
    remaining_by_age = max(0.5, base_life - age_years)
    pd_life_cap = {
        5: 20.0,
        4: 12.0,
        3: 6.5,
        2: 2.5,
        1: 0.6,
    }[health_index]
    rul_years = round(float(min(remaining_by_age, pd_life_cap)), 1)

    status_text, status_color = HEALTH_LABELS[health_index]

    # Asset-specific maintenance actions & sensor guidance (Section 5.1 & 5.2)
    if asset_type == "MV Cable":
        if health_index >= 4:
            action_summary = "Log PD trend; continue routine periodic HFCT/UHF monitoring on cable sheath & joints."
            detailed_steps = [
                "Archive PRPD & DWT feature baseline in SCADA/CMMS history.",
                "Verify earthing screen continuity and termination creepage distances.",
                "Re-test on scheduled condition-monitoring interval (6–12 months)."
            ]
        elif health_index == 3:
            action_summary = "Increase monitoring frequency; inspect cable joints/terminations for moisture or surface tracking."
            detailed_steps = [
                "Shorten PD polling interval to weekly/bi-weekly.",
                "Perform localized HFCT + acoustic/UHF checks on splices and terminations.",
                "Check moisture ingress / stress-cone seal integrity before winter/wet load peaks."
            ]
        elif health_index == 2:
            action_summary = "Start planning process for cable section or joint/termination replacement."
            detailed_steps = [
                "Initiate outage planning, spare cable/joint procurement, and crew scheduling.",
                "Run continuous trending on apparent charge (pC) and pulse repetition rate.",
                "Avoid sustained overloading on affected MV feeder until intervention is scheduled."
            ]
        else:  # health_index == 1
            action_summary = "High fault/breakdown risk: schedule immediate de-energization & cable/joint replacement."
            detailed_steps = [
                "Escalate critical alert to control room / SCADA operator immediately.",
                "Transfer feeder load to alternate MV path if network topology allows.",
                "Execute urgent replacement of degraded cable segment, joint, or termination."
            ]
        recommended_sensor = "HFCT (Earthing Conductor) + UHF / Acoustic at Joints & Terminations"
    else:  # MV Switchgear
        if health_index >= 4:
            action_summary = "Log diagnostic result; maintain standard switchgear inspection & thermal/PD schedule."
            detailed_steps = [
                "Record baseline DWT signature and pulse count for compartment.",
                "Verify compartment door seals and status indicators during routine walkdown.",
                "Keep standard preventive maintenance interval."
            ]
        elif health_index == 3:
            action_summary = "Increase inspection frequency; inspect bus-bar supports, insulators & compartment heaters."
            detailed_steps = [
                "Increase PD monitoring cadence and log phase-resolved patterns.",
                "Inspect epoxy bushings, bus-bar supports, and barrier surfaces for tracking/dust.",
                "Verify anti-condensation heaters and relative humidity inside switchgear panels."
            ]
        elif health_index == 2:
            action_summary = "Plan targeted maintenance outage: clean/recondition insulation or replace degraded component."
            detailed_steps = [
                "Schedule planned bay outage with grid operations.",
                "Inspect/clean bushings and bus-bar insulators or replace compromised bushing/support.",
                "Re-verify PD levels post-maintenance before returning bay to normal load."
            ]
        else:  # health_index == 1
            action_summary = "Critical switchgear insulation risk: isolate affected bay & replace/remediate immediately."
            detailed_steps = [
                "Trigger urgent substation alarm and coordinate immediate bay isolation.",
                "Re-route load via bus coupler / parallel switchgear feeder.",
                "Replace failed bushing/insulator assembly and perform acceptance PD check."
            ]
        recommended_sensor = "UHF Compartment Sensor + HFCT on Ground / D-dot Coupler"

    return {
        "health_index": health_index,
        "status_text": status_text,
        "status_color": status_color,
        "risk_score": round(risk_score, 1),
        "rul_years": rul_years,
        "age_years": age_years,
        "action_summary": action_summary,
        "detailed_steps": detailed_steps,
        "recommended_sensor": recommended_sensor,
    }
