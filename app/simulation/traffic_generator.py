"""Scenario-based SUMO route and configuration generator."""

from __future__ import annotations

import random
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from app.simulation.network import _write_xml
from app.simulation.vehicles import CORRIDOR_ROUTES, DEFAULT_VEHICLE_TYPES
from app.utils.config import settings
from app.utils.logger import get_logger

logger = get_logger(__name__)

ScenarioName = Literal[
    "low",
    "medium",
    "high",
    "peak",
    "uneven",
    "office_rush",
    "school_zone",
    "freight_corridor",
    "event_egress",
]


@dataclass(frozen=True)
class ScenarioDemandProfile:
    """Traffic volume, directional split, and realistic fleet composition for a scenario."""

    name: ScenarioName
    title: str
    description: str
    total_vehicles: int
    eb_share: float
    wb_share: float
    cross_share: float
    turning_share: float
    platoon_burstiness: float
    pedestrian_count: int
    cross_hotspots: tuple[str, ...] = ()
    vtype_weights: dict[str, float] = field(default_factory=dict)


SCENARIO_PROFILES: dict[ScenarioName, ScenarioDemandProfile] = {
    "low": ScenarioDemandProfile(
        name="low",
        title="Scenario A — Low Off-Peak",
        description="Light off-peak urban traffic (~120 vehicles) with steady arterial flow.",
        total_vehicles=120,
        eb_share=0.45,
        wb_share=0.25,
        cross_share=0.20,
        turning_share=0.10,
        platoon_burstiness=0.25,
        pedestrian_count=16,
    ),
    "medium": ScenarioDemandProfile(
        name="medium",
        title="Scenario B — Medium Urban",
        description="Balanced daytime arterial traffic (~260 vehicles) with mixed commuters.",
        total_vehicles=260,
        eb_share=0.45,
        wb_share=0.25,
        cross_share=0.20,
        turning_share=0.10,
        platoon_burstiness=0.45,
        pedestrian_count=28,
    ),
    "high": ScenarioDemandProfile(
        name="high",
        title="Scenario C — High Commuter",
        description="Heavy commuter volume (~420 vehicles) forming dense multi-signal platoons.",
        total_vehicles=420,
        eb_share=0.46,
        wb_share=0.24,
        cross_share=0.20,
        turning_share=0.10,
        platoon_burstiness=0.60,
        pedestrian_count=40,
    ),
    "peak": ScenarioDemandProfile(
        name="peak",
        title="Scenario D — Peak Saturation",
        description="Peak-hour saturation demand (~580 vehicles) testing anti-spillback gating.",
        total_vehicles=580,
        eb_share=0.46,
        wb_share=0.24,
        cross_share=0.20,
        turning_share=0.10,
        platoon_burstiness=0.72,
        pedestrian_count=52,
    ),
    "uneven": ScenarioDemandProfile(
        name="uneven",
        title="Scenario E — Uneven Surge",
        description="Asymmetric Eastbound wave + J2/J3 cross-street spike (~340 vehicles).",
        total_vehicles=340,
        eb_share=0.55,
        wb_share=0.12,
        cross_share=0.23,
        turning_share=0.10,
        platoon_burstiness=0.65,
        pedestrian_count=36,
        cross_hotspots=("ns_j2", "sn_j2", "ns_j3", "sn_j3"),
    ),
    "office_rush": ScenarioDemandProfile(
        name="office_rush",
        title="Corporate & Office Morning Rush",
        description="Company fleet cars (40%), commuter sedans, shuttle buses & two-wheelers heading to business park (~380 vehicles).",
        total_vehicles=380,
        eb_share=0.56,
        wb_share=0.14,
        cross_share=0.18,
        turning_share=0.12,
        platoon_burstiness=0.68,
        pedestrian_count=44,
        cross_hotspots=("ns_j3", "sn_j3"),
        vtype_weights={
            "company_car": 0.40,
            "private_car": 0.28,
            "suv": 0.10,
            "motorcycle": 0.11,
            "city_bus": 0.07,
            "delivery_van": 0.03,
            "heavy_truck": 0.01,
        },
    ),
    "school_zone": ScenarioDemandProfile(
        name="school_zone",
        title="School & Residential Crossing Peak",
        description="High SUV/bus share and heavy pedestrian crossings around J2 & J3 (~290 vehicles, 65 pedestrians).",
        total_vehicles=290,
        eb_share=0.38,
        wb_share=0.22,
        cross_share=0.28,
        turning_share=0.12,
        platoon_burstiness=0.45,
        pedestrian_count=65,
        cross_hotspots=("ns_j2", "sn_j2", "ns_j3", "sn_j3"),
        vtype_weights={
            "company_car": 0.18,
            "private_car": 0.30,
            "suv": 0.30,
            "city_bus": 0.14,
            "motorcycle": 0.05,
            "delivery_van": 0.02,
            "heavy_truck": 0.01,
        },
    ),
    "freight_corridor": ScenarioDemandProfile(
        name="freight_corridor",
        title="Industrial Freight & Delivery Corridor",
        description="Heavy logistics trucks (26%) & commercial delivery vans (26%) with slower platoon acceleration (~310 vehicles).",
        total_vehicles=310,
        eb_share=0.48,
        wb_share=0.28,
        cross_share=0.14,
        turning_share=0.10,
        platoon_burstiness=0.55,
        pedestrian_count=18,
        vtype_weights={
            "heavy_truck": 0.26,
            "delivery_van": 0.26,
            "company_car": 0.20,
            "private_car": 0.18,
            "suv": 0.06,
            "city_bus": 0.02,
            "motorcycle": 0.02,
        },
    ),
    "event_egress": ScenarioDemandProfile(
        name="event_egress",
        title="Stadium / Event Egress Burst",
        description="High-burst outbound waves (~460 vehicles, 70 pedestrians) with heavy turning exits.",
        total_vehicles=460,
        eb_share=0.50,
        wb_share=0.16,
        cross_share=0.16,
        turning_share=0.18,
        platoon_burstiness=0.78,
        pedestrian_count=70,
        cross_hotspots=("ns_j1", "sn_j1", "ns_j2", "sn_j2"),
        vtype_weights={
            "private_car": 0.36,
            "company_car": 0.22,
            "suv": 0.20,
            "city_bus": 0.10,
            "motorcycle": 0.08,
            "delivery_van": 0.03,
            "heavy_truck": 0.01,
        },
    ),
}


def _choose_weighted_vtype(rng: random.Random, custom_weights: dict[str, float] | None = None) -> str:
    type_ids = [spec.type_id for spec in DEFAULT_VEHICLE_TYPES]
    if custom_weights:
        weights = [max(0.0, float(custom_weights.get(tid, 0.0))) for tid in type_ids]
        if sum(weights) > 0:
            return rng.choices(type_ids, weights=weights, k=1)[0]
    weights = [spec.probability for spec in DEFAULT_VEHICLE_TYPES]
    return rng.choices(type_ids, weights=weights, k=1)[0]


def _choose_route_for_category(
    rng: random.Random,
    category: str,
    hotspots: tuple[str, ...],
) -> str:
    candidates = [r for r in CORRIDOR_ROUTES if r.category == category]
    if not candidates:
        raise ValueError(f"No routes configured for category '{category}'")
    weights = [
        r.weight * (2.2 if r.route_id in hotspots else 1.0)
        for r in candidates
    ]
    return rng.choices(candidates, weights=weights, k=1)[0].route_id


def generate_routes_xml(
    scenario: ScenarioName = "medium",
    duration_sec: int | None = None,
    seed: int | None = None,
    output_path: Path | None = None,
) -> Path:
    """Generate deterministic SUMO route XML (.rou.xml) for a scenario and seed."""
    profile = SCENARIO_PROFILES[scenario]
    sim_duration = duration_sec or settings.simulation_duration_sec
    rng = random.Random(seed if seed is not None else settings.default_seed)

    out_path = output_path or (settings.routes_dir / f"corridor_{scenario}_seed{seed or settings.default_seed}.rou.xml")
    root = ET.Element("routes")

    for spec in DEFAULT_VEHICLE_TYPES:
        ET.SubElement(
            root,
            "vType",
            id=spec.type_id,
            vClass=spec.vclass,
            length=f"{spec.length:.1f}",
            minGap=f"{spec.min_gap:.1f}",
            accel=f"{spec.accel:.1f}",
            decel=f"{spec.decel:.1f}",
            maxSpeed=f"{spec.max_speed:.2f}",
            sigma=f"{spec.sigma:.2f}",
            color=spec.color,
        )

    for route in CORRIDOR_ROUTES:
        ET.SubElement(
            root,
            "route",
            id=route.route_id,
            edges=" ".join(route.edges),
        )

    depart_horizon = max(60, sim_duration - 160)

    categories = ("arterial_eb", "arterial_wb", "cross_ns", "turning")
    cat_weights = (
        profile.eb_share,
        profile.wb_share,
        profile.cross_share,
        profile.turning_share,
    )

    events: list[tuple[float, str, str]] = []
    num_waves = max(4, depart_horizon // 45)
    wave_times = sorted(rng.uniform(5.0, float(depart_horizon - 15)) for _ in range(num_waves))

    for _ in range(profile.total_vehicles):
        cat = rng.choices(categories, weights=cat_weights, k=1)[0]
        route_id = _choose_route_for_category(rng, cat, profile.cross_hotspots)
        vtype_id = _choose_weighted_vtype(rng, profile.vtype_weights)

        if cat in ("arterial_eb", "arterial_wb") and rng.random() < profile.platoon_burstiness:
            wave_center = rng.choice(wave_times)
            depart = max(0.0, min(float(depart_horizon), rng.gauss(wave_center, 4.5)))
        else:
            depart = rng.uniform(0.0, float(depart_horizon))

        events.append((depart, vtype_id, route_id))

    events.sort(key=lambda item: item[0])

    for idx, (depart, vtype_id, route_id) in enumerate(events):
        ET.SubElement(
            root,
            "vehicle",
            id=f"veh_{idx:04d}",
            type=vtype_id,
            route=route_id,
            depart=f"{depart:.2f}",
            departLane="best",
            departSpeed="max",
        )

    ped_crossings = [
        ("W0_J1", "J1_J2"),
        ("N1_J1", "J1_S1"),
        ("J1_J2", "J2_J3"),
        ("N2_J2", "J2_S2"),
        ("J2_J3", "J3_J4"),
        ("N3_J3", "J3_S3"),
        ("J3_J4", "J4_E5"),
        ("N4_J4", "J4_S4"),
    ]
    ped_times = sorted(rng.uniform(5.0, float(depart_horizon)) for _ in range(profile.pedestrian_count))
    for p_idx, p_depart in enumerate(ped_times):
        from_edge, to_edge = ped_crossings[p_idx % len(ped_crossings)]
        person = ET.SubElement(
            root,
            "person",
            id=f"ped_{p_idx:03d}",
            depart=f"{p_depart:.2f}",
        )
        ET.SubElement(
            person,
            "walk",
            **{"from": from_edge, "to": to_edge, "departPos": "-20", "arrivalPos": "20"},
        )

    _write_xml(root, out_path)
    logger.info(
        "Generated %d vehicles and %d pedestrians for scenario '%s' -> %s",
        len(events),
        len(ped_times),
        scenario,
        out_path,
    )
    return out_path


def generate_sumocfg(
    net_file: Path,
    route_file: Path,
    duration_sec: int | None = None,
    step_length: float | None = None,
    output_path: Path | None = None,
    tripinfo_file: Path | None = None,
) -> Path:
    """Create a SUMO configuration (.sumocfg) linking network and routes."""
    sim_duration = duration_sec or settings.simulation_duration_sec
    step = step_length or settings.sumo_step_length
    cfg_path = output_path or (settings.config_dir / f"{route_file.stem}.sumocfg")

    root = ET.Element("configuration")
    inp = ET.SubElement(root, "input")
    ET.SubElement(inp, "net-file", value=str(net_file.resolve()))
    ET.SubElement(inp, "route-files", value=str(route_file.resolve()))

    time_el = ET.SubElement(root, "time")
    ET.SubElement(time_el, "begin", value="0")
    ET.SubElement(time_el, "end", value=str(sim_duration))
    ET.SubElement(time_el, "step-length", value=f"{step:.2f}")

    proc = ET.SubElement(root, "processing")
    ET.SubElement(proc, "time-to-teleport", value="300")
    ET.SubElement(proc, "ignore-route-errors", value="false")

    if tripinfo_file is not None:
        rep = ET.SubElement(root, "output")
        ET.SubElement(rep, "tripinfo-output", value=str(tripinfo_file.resolve()))

    _write_xml(root, cfg_path)
    return cfg_path
