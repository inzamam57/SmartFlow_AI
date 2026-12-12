"""SUMO 4-intersection arterial road network builder using netconvert."""

from __future__ import annotations

import subprocess
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

from app.utils.config import resolve_sumo_binary, resolve_sumo_home, settings
from app.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class CorridorGeometry:
    """Geometric layout of the 4-intersection arterial corridor."""

    west_entry_m: float = settings.west_entry_length_m
    inter_signal_distances_m: tuple[float, float, float] = settings.inter_signal_distances_m
    east_exit_m: float = settings.east_exit_length_m
    cross_street_m: float = settings.cross_street_length_m
    arterial_speed_mps: float = settings.arterial_speed_limit_mps
    cross_speed_mps: float = settings.cross_speed_limit_mps
    arterial_lanes: int = settings.arterial_lanes
    cross_lanes: int = settings.cross_lanes

    @property
    def signal_ids(self) -> tuple[str, str, str, str]:
        return ("J1", "J2", "J3", "J4")

    @property
    def junction_x_positions(self) -> dict[str, float]:
        x1 = self.west_entry_m
        x2 = x1 + self.inter_signal_distances_m[0]
        x3 = x2 + self.inter_signal_distances_m[1]
        x4 = x3 + self.inter_signal_distances_m[2]
        x5 = x4 + self.east_exit_m
        return {
            "W0": 0.0,
            "J1": x1,
            "J2": x2,
            "J3": x3,
            "J4": x4,
            "E5": x5,
        }


def _indent_xml(elem: ET.Element, level: int = 0) -> None:
    indent = "\n" + level * "    "
    if len(elem):
        if not elem.text or not elem.text.strip():
            elem.text = indent + "    "
        for child in elem:
            _indent_xml(child, level + 1)
        if not child.tail or not child.tail.strip():  # type: ignore[undefined-loop-variable]
            child.tail = indent
    elif level and (not elem.tail or not elem.tail.strip()):
        elem.tail = indent


def _write_xml(root: ET.Element, path: Path) -> None:
    _indent_xml(root)
    tree = ET.ElementTree(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    tree.write(path, encoding="utf-8", xml_declaration=True)


def generate_nodes_xml(geometry: CorridorGeometry, output_path: Path) -> Path:
    """Create SUMO .nod.xml with 4 signalized intersections and boundary nodes."""
    root = ET.Element("nodes")
    x_pos = geometry.junction_x_positions

    ET.SubElement(root, "node", id="W0", x=f"{x_pos['W0']:.1f}", y="0.0", type="priority")
    for idx, jid in enumerate(geometry.signal_ids, start=1):
        jx = x_pos[jid]
        ET.SubElement(
            root,
            "node",
            id=jid,
            x=f"{jx:.1f}",
            y="0.0",
            type="traffic_light",
            tl=jid,
        )
        ET.SubElement(
            root,
            "node",
            id=f"N{idx}",
            x=f"{jx:.1f}",
            y=f"{geometry.cross_street_m:.1f}",
            type="priority",
        )
        ET.SubElement(
            root,
            "node",
            id=f"S{idx}",
            x=f"{jx:.1f}",
            y=f"{-geometry.cross_street_m:.1f}",
            type="priority",
        )

    ET.SubElement(root, "node", id="E5", x=f"{x_pos['E5']:.1f}", y="0.0", type="priority")
    _write_xml(root, output_path)
    return output_path


def generate_edges_xml(geometry: CorridorGeometry, output_path: Path) -> Path:
    """Create SUMO .edg.xml for arterial corridor and cross streets with sidewalks."""
    root = ET.Element("edges")
    chain = ["W0", "J1", "J2", "J3", "J4", "E5"]

    for u, v in zip(chain[:-1], chain[1:]):
        # Westbound -> Eastbound main arterial
        ET.SubElement(
            root,
            "edge",
            id=f"{u}_{v}",
            **{
                "from": u,
                "to": v,
                "priority": "3",
                "numLanes": str(geometry.arterial_lanes),
                "speed": f"{geometry.arterial_speed_mps:.2f}",
                "sidewalkWidth": "2.0",
            },
        )
        # Eastbound -> Westbound reverse arterial
        ET.SubElement(
            root,
            "edge",
            id=f"{v}_{u}",
            **{
                "from": v,
                "to": u,
                "priority": "3",
                "numLanes": str(geometry.arterial_lanes),
                "speed": f"{geometry.arterial_speed_mps:.2f}",
                "sidewalkWidth": "2.0",
            },
        )

    for idx, jid in enumerate(geometry.signal_ids, start=1):
        for ext in (f"N{idx}", f"S{idx}"):
            ET.SubElement(
                root,
                "edge",
                id=f"{ext}_{jid}",
                **{
                    "from": ext,
                    "to": jid,
                    "priority": "2",
                    "numLanes": str(geometry.cross_lanes),
                    "speed": f"{geometry.cross_speed_mps:.2f}",
                    "sidewalkWidth": "2.0",
                },
            )
            ET.SubElement(
                root,
                "edge",
                id=f"{jid}_{ext}",
                **{
                    "from": jid,
                    "to": ext,
                    "priority": "2",
                    "numLanes": str(geometry.cross_lanes),
                    "speed": f"{geometry.cross_speed_mps:.2f}",
                    "sidewalkWidth": "2.0",
                },
            )

    _write_xml(root, output_path)
    return output_path


def build_corridor_network(
    geometry: CorridorGeometry | None = None,
    network_dir: Path | None = None,
) -> Path:
    """Compile the 4-intersection SUMO road network (.net.xml) using netconvert."""
    geom = geometry or CorridorGeometry()
    out_dir = network_dir or settings.network_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    sumo_home = resolve_sumo_home(settings.sumo_home)
    netconvert_bin = resolve_sumo_binary("netconvert", sumo_home)

    nod_file = generate_nodes_xml(geom, out_dir / "corridor.nod.xml")
    edg_file = generate_edges_xml(geom, out_dir / "corridor.edg.xml")
    net_file = out_dir / "corridor.net.xml"

    cmd = [
        netconvert_bin,
        "--node-files",
        str(nod_file),
        "--edge-files",
        str(edg_file),
        "--output-file",
        str(net_file),
        "--tls.guess",
        "true",
        "--tls.yellow.time",
        str(settings.yellow_sec),
        "--tls.allred.time",
        str(settings.all_red_sec),
        "--crossings.guess",
        "true",
        "--no-turnarounds",
        "true",
        "--junctions.corner-detail",
        "5",
    ]
    logger.info("Building SUMO network via netconvert: %s", " ".join(cmd))
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(
            f"netconvert failed (code {result.returncode}): {result.stderr.strip()}"
        )

    logger.info("SUMO network built successfully at %s", net_file)
    return net_file
