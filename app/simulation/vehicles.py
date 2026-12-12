"""Realistic vehicle type definitions and corridor route templates for SUMO."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class VehicleTypeSpec:
    """SUMO vType specification."""

    type_id: str
    label: str
    vclass: str
    length: float
    min_gap: float
    accel: float
    decel: float
    max_speed: float
    sigma: float
    color: str
    probability: float


DEFAULT_VEHICLE_TYPES: tuple[VehicleTypeSpec, ...] = (
    VehicleTypeSpec(
        type_id="company_car",
        label="Company Fleet Car",
        vclass="passenger",
        length=4.7,
        min_gap=2.0,
        accel=2.7,
        decel=4.5,
        max_speed=15.5,
        sigma=0.30,
        color="0.06,0.65,0.91",  # Corporate sky-blue
        probability=0.26,
    ),
    VehicleTypeSpec(
        type_id="private_car",
        label="Private Commuter Car",
        vclass="passenger",
        length=4.4,
        min_gap=2.0,
        accel=2.6,
        decel=4.5,
        max_speed=15.0,
        sigma=0.38,
        color="0.38,0.65,0.98",
        probability=0.32,
    ),
    VehicleTypeSpec(
        type_id="suv",
        label="Family / Executive SUV",
        vclass="passenger",
        length=5.0,
        min_gap=2.2,
        accel=2.3,
        decel=4.2,
        max_speed=14.5,
        sigma=0.35,
        color="0.96,0.75,0.18",
        probability=0.14,
    ),
    VehicleTypeSpec(
        type_id="motorcycle",
        label="Two-Wheeler",
        vclass="motorcycle",
        length=2.2,
        min_gap=1.4,
        accel=3.2,
        decel=5.0,
        max_speed=16.0,
        sigma=0.40,
        color="0.52,0.80,0.09",
        probability=0.08,
    ),
    VehicleTypeSpec(
        type_id="delivery_van",
        label="Commercial Delivery Van",
        vclass="delivery",
        length=6.0,
        min_gap=2.4,
        accel=1.9,
        decel=3.8,
        max_speed=13.2,
        sigma=0.32,
        color="0.18,0.83,0.75",
        probability=0.08,
    ),
    VehicleTypeSpec(
        type_id="city_bus",
        label="City / Shuttle Bus",
        vclass="bus",
        length=11.5,
        min_gap=3.0,
        accel=1.2,
        decel=3.2,
        max_speed=11.8,
        sigma=0.25,
        color="0.66,0.33,0.97",
        probability=0.05,
    ),
    VehicleTypeSpec(
        type_id="heavy_truck",
        label="Logistics Heavy Truck",
        vclass="truck",
        length=9.5,
        min_gap=3.0,
        accel=1.1,
        decel=3.2,
        max_speed=11.5,
        sigma=0.28,
        color="0.98,0.45,0.09",
        probability=0.07,
    ),
)

VEHICLE_TYPE_BY_ID: dict[str, VehicleTypeSpec] = {
    spec.type_id: spec for spec in DEFAULT_VEHICLE_TYPES
}


@dataclass(frozen=True)
class RouteSpec:
    """Named route through the 4-intersection corridor."""

    route_id: str
    edges: tuple[str, ...]
    category: str  # "arterial_eb", "arterial_wb", "cross_ns", "turning"
    weight: float


CORRIDOR_ROUTES: tuple[RouteSpec, ...] = (
    # Primary Eastbound arterial (W0 -> E5)
    RouteSpec(
        route_id="eb_full",
        edges=("W0_J1", "J1_J2", "J2_J3", "J3_J4", "J4_E5"),
        category="arterial_eb",
        weight=1.0,
    ),
    # Primary Westbound arterial (E5 -> W0)
    RouteSpec(
        route_id="wb_full",
        edges=("E5_J4", "J4_J3", "J3_J2", "J2_J1", "J1_W0"),
        category="arterial_wb",
        weight=0.55,
    ),
    # Cross-street through movements at J1..J4
    RouteSpec("ns_j1", ("N1_J1", "J1_S1"), "cross_ns", 0.25),
    RouteSpec("sn_j1", ("S1_J1", "J1_N1"), "cross_ns", 0.25),
    RouteSpec("ns_j2", ("N2_J2", "J2_S2"), "cross_ns", 0.25),
    RouteSpec("sn_j2", ("S2_J2", "J2_N2"), "cross_ns", 0.25),
    RouteSpec("ns_j3", ("N3_J3", "J3_S3"), "cross_ns", 0.25),
    RouteSpec("sn_j3", ("S3_J3", "J3_N3"), "cross_ns", 0.25),
    RouteSpec("ns_j4", ("N4_J4", "J4_S4"), "cross_ns", 0.25),
    RouteSpec("sn_j4", ("S4_J4", "J4_N4"), "cross_ns", 0.25),
    # Turning / local entry-exit routes onto arterial
    RouteSpec("turn_w0_s2", ("W0_J1", "J1_J2", "J2_S2"), "turning", 0.15),
    RouteSpec("turn_n1_e5", ("N1_J1", "J1_J2", "J2_J3", "J3_J4", "J4_E5"), "turning", 0.18),
    RouteSpec("turn_s2_e5", ("S2_J2", "J2_J3", "J3_J4", "J4_E5"), "turning", 0.18),
    RouteSpec("turn_e5_n3", ("E5_J4", "J4_J3", "J3_N3"), "turning", 0.14),
    RouteSpec("turn_n4_w0", ("N4_J4", "J4_J3", "J3_J2", "J2_J1", "J1_W0"), "turning", 0.14),
)
