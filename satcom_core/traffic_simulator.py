"""
traffic_simulator.py

Generates synthetic, realistic multi-beam SATCOM traffic demand
(historical + live) and models real-world operational scenarios:

  - Rain fade / weather attenuation (ITU-R style simplified model)
  - Demand surge (e.g. news event, disaster, sports broadcast)
  - Beam handover (LEO satellite passing overhead)
  - RF interference / jamming
  - Emergency / government traffic override

Each beam represents a coverage cell (spot beam) served by the
satellite constellation, with its own priority class, base demand,
and geographic attenuation characteristics.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Optional


PRIORITY_WEIGHTS = {
    "Emergency/Govt": 4.0,
    "Maritime/Aero": 3.0,
    "Enterprise": 2.0,
    "Consumer Broadband": 1.0,
}


@dataclass
class Beam:
    beam_id: str
    region: str
    priority: str
    base_demand_mbps: float          # average baseline demand
    peak_multiplier: float           # how "spiky" this beam's traffic is
    lat: float
    lon: float
    rain_zone: str = "B"             # ITU-R rain climate zone (A-low .. P-high)
    users: int = 500


RAIN_ZONE_SEVERITY = {
    "A": 0.4, "B": 0.7, "C": 1.0, "D": 1.3, "E": 1.6,
    "F": 1.0, "K": 1.9, "M": 2.4, "N": 2.9, "P": 3.6,
}


def default_beam_config(n_beams: int = 8, seed: int = 42) -> list[Beam]:
    """Create a reproducible, realistic set of spot beams."""
    rng = np.random.default_rng(seed)
    regions = [
        "North America - East", "North America - West", "Europe - Central",
        "South Asia", "Southeast Asia", "Middle East", "South America",
        "Sub-Saharan Africa", "Oceania", "North Atlantic (Maritime)",
        "Trans-Pacific (Aero)", "Arctic Corridor",
    ]
    priorities = list(PRIORITY_WEIGHTS.keys())
    rain_zones = list(RAIN_ZONE_SEVERITY.keys())

    beams = []
    for i in range(n_beams):
        region = regions[i % len(regions)]
        is_maritime_aero = "Maritime" in region or "Aero" in region
        priority = "Maritime/Aero" if is_maritime_aero else rng.choice(
            ["Emergency/Govt", "Enterprise", "Consumer Broadband"],
            p=[0.1, 0.35, 0.55],
        )
        beams.append(
            Beam(
                beam_id=f"BEAM-{i+1:02d}",
                region=region,
                priority=priority,
                base_demand_mbps=float(rng.uniform(150, 650)),
                peak_multiplier=float(rng.uniform(1.4, 2.6)),
                lat=float(rng.uniform(-60, 70)),
                lon=float(rng.uniform(-180, 180)),
                rain_zone=str(rng.choice(rain_zones)),
                users=int(rng.integers(80, 4000)),
            )
        )
    return beams


def _diurnal_pattern(hour: float, peak_hour: float = 20.0, width: float = 4.5) -> float:
    """Smooth day/night usage curve (busy evenings, quiet early morning)."""
    return 0.55 + 0.45 * np.exp(-((hour - peak_hour) ** 2) / (2 * width ** 2)) \
        + 0.15 * np.exp(-((hour - 8.5) ** 2) / (2 * 2.0 ** 2))


def generate_history(
    beams: list[Beam],
    periods: int = 24 * 14,
    freq_minutes: int = 60,
    seed: int = 7,
) -> pd.DataFrame:
    """
    Generate `periods` timesteps of historical per-beam demand (Mbps),
    with daily seasonality, weekly seasonality, mild trend, and noise.
    Returns a tidy long-format DataFrame:
        timestamp, beam_id, region, priority, demand_mbps
    """
    rng = np.random.default_rng(seed)
    start = pd.Timestamp.now().floor("h") - pd.Timedelta(minutes=freq_minutes * periods)
    timestamps = pd.date_range(start, periods=periods, freq=f"{freq_minutes}min")

    rows = []
    for beam in beams:
        # slow upward trend (traffic growth) + weekly seasonality bump on weekdays
        trend = np.linspace(0, rng.uniform(0.05, 0.25), periods)
        for idx, ts in enumerate(timestamps):
            hour = ts.hour + ts.minute / 60
            dow = ts.dayofweek
            weekday_factor = 1.08 if dow < 5 else 0.9
            diurnal = _diurnal_pattern(hour)
            noise = rng.normal(0, 0.06)
            spike = 0.0
            if rng.random() < 0.01:  # rare organic spike (viral event, local outage elsewhere, etc.)
                spike = rng.uniform(0.3, 0.9)

            factor = diurnal * weekday_factor * (1 + trend[idx]) * beam.peak_multiplier
            demand = beam.base_demand_mbps * (factor + noise + spike)
            demand = max(demand, beam.base_demand_mbps * 0.15)

            rows.append(
                {
                    "timestamp": ts,
                    "beam_id": beam.beam_id,
                    "region": beam.region,
                    "priority": beam.priority,
                    "demand_mbps": demand,
                }
            )
    return pd.DataFrame(rows)


def next_true_demand(beam: Beam, ts: pd.Timestamp, rng: np.random.Generator) -> float:
    """Ground-truth demand generator used during the live simulation loop."""
    hour = ts.hour + ts.minute / 60
    dow = ts.dayofweek
    weekday_factor = 1.08 if dow < 5 else 0.9
    diurnal = _diurnal_pattern(hour)
    noise = rng.normal(0, 0.06)
    factor = diurnal * weekday_factor * beam.peak_multiplier
    demand = beam.base_demand_mbps * (factor + noise)
    return max(demand, beam.base_demand_mbps * 0.15)


# ---------------------------------------------------------------------------
# Scenario models
# ---------------------------------------------------------------------------

def rain_fade_attenuation(beam: Beam, intensity: float) -> float:
    """
    Simplified rain-fade capacity attenuation factor in [0,1].
    intensity in [0,1] represents storm strength; scaled by the beam's
    ITU-R rain-zone climatological severity.
    Returns the *fraction of nominal capacity still usable*.
    """
    severity = RAIN_ZONE_SEVERITY.get(beam.rain_zone, 1.0)
    attenuation_db = intensity * severity * 6.0   # up to ~6 dB/severity-unit at max intensity
    # Convert dB attenuation to a linear capacity fraction via Shannon-ish derating
    fraction = 10 ** (-attenuation_db / 20)
    return float(np.clip(fraction, 0.05, 1.0))


def apply_scenario(
    df_row_demand: dict,
    beams: list[Beam],
    scenario: str,
    params: dict,
) -> tuple[dict, dict]:
    """
    Given current-timestep demand per beam_id (dict) and a scenario name,
    return (adjusted_demand, capacity_derate) both as {beam_id: value} dicts.
    capacity_derate is a multiplicative factor in (0,1] applied to each
    beam's normally-available capacity share.
    """
    beam_by_id = {b.beam_id: b for b in beams}
    demand = dict(df_row_demand)
    derate = {bid: 1.0 for bid in demand}

    if scenario == "Normal Operations":
        pass

    elif scenario == "Rain Fade (Weather)":
        affected = params.get("affected_beams", list(demand.keys())[:3])
        intensity = params.get("intensity", 0.6)
        for bid in affected:
            if bid in beam_by_id:
                derate[bid] = rain_fade_attenuation(beam_by_id[bid], intensity)

    elif scenario == "Demand Surge (Event/Disaster)":
        target = params.get("target_beam")
        multiplier = params.get("multiplier", 3.0)
        if target in demand:
            demand[target] = demand[target] * multiplier

    elif scenario == "Beam Handover (LEO Pass)":
        outgoing = params.get("outgoing_beam")
        incoming = params.get("incoming_beam")
        progress = params.get("progress", 0.5)  # 0 = fully outgoing, 1 = fully incoming
        if outgoing in derate:
            derate[outgoing] = max(0.05, 1 - progress)
        if incoming in derate:
            derate[incoming] = max(derate.get(incoming, 1.0), progress)

    elif scenario == "RF Interference / Jamming":
        affected = params.get("affected_beams", list(demand.keys())[:2])
        severity = params.get("severity", 0.5)
        for bid in affected:
            derate[bid] = max(0.1, 1 - severity)

    elif scenario == "Emergency Override":
        # Emergency/Govt beams get protected capacity; everyone else derates slightly
        boost_beams = [b.beam_id for b in beams if b.priority == "Emergency/Govt"]
        for bid in demand:
            if bid in boost_beams:
                demand[bid] *= params.get("emergency_multiplier", 2.0)
            else:
                derate[bid] = min(derate[bid], 0.85)

    return demand, derate