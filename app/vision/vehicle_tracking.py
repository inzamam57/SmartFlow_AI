"""Multi-object vehicle tracking, speed estimation, and video stream processor (Module 8)."""

from __future__ import annotations

import math
from dataclasses import dataclass

from app.vision.vehicle_detection import DetectedVehicle, YOLOVehicleDetector


@dataclass
class TrackedVehicle:
    """Tracked vehicle state across consecutive frames."""

    track_id: int
    centroid: tuple[float, float]
    class_name: str
    estimated_speed_mps: float
    missed_frames: int = 0


@dataclass(frozen=True)
class FrameTrafficEstimate:
    """Aggregated CV traffic metrics extracted from a single video frame."""

    frame_index: int
    vehicle_count: int
    avg_speed_mps: float
    density_vpkm: float
    class_counts: dict[str, int]
    tracks: list[TrackedVehicle]


class VehicleTracker:
    """Nearest-centroid tracker with calibrated pixel-to-meter speed estimation."""

    def __init__(
        self,
        max_match_distance_px: float = 65.0,
        max_missed_frames: int = 8,
        meters_per_pixel: float = 0.08,
        segment_length_m: float = 150.0,
    ) -> None:
        self.max_match_distance_px = max_match_distance_px
        self.max_missed_frames = max_missed_frames
        self.meters_per_pixel = meters_per_pixel
        self.segment_length_m = max(1.0, segment_length_m)
        self._next_id = 1
        self.tracks: dict[int, TrackedVehicle] = {}

    def update(
        self,
        detections: list[DetectedVehicle],
        dt_sec: float = 1.0 / 30.0,
        frame_index: int = 0,
    ) -> FrameTrafficEstimate:
        """Associate detections with existing tracks and estimate speed and density."""
        dt = max(1e-3, dt_sec)
        unmatched_det_indices = set(range(len(detections)))
        matched_track_ids: set[int] = set()

        # Greedy nearest-centroid matching
        pairs: list[tuple[float, int, int]] = []
        for tid, track in self.tracks.items():
            for d_idx, det in enumerate(detections):
                dist = math.hypot(
                    det.centroid[0] - track.centroid[0],
                    det.centroid[1] - track.centroid[1],
                )
                if dist <= self.max_match_distance_px:
                    pairs.append((dist, tid, d_idx))
        pairs.sort(key=lambda item: item[0])

        for dist_px, tid, d_idx in pairs:
            if tid in matched_track_ids or d_idx not in unmatched_det_indices:
                continue
            det = detections[d_idx]
            speed_mps = (dist_px * self.meters_per_pixel) / dt
            self.tracks[tid] = TrackedVehicle(
                track_id=tid,
                centroid=det.centroid,
                class_name=det.class_name,
                estimated_speed_mps=round(speed_mps, 2),
                missed_frames=0,
            )
            matched_track_ids.add(tid)
            unmatched_det_indices.remove(d_idx)

        # Age unmatched tracks
        stale_ids = []
        for tid, track in self.tracks.items():
            if tid not in matched_track_ids:
                track.missed_frames += 1
                if track.missed_frames > self.max_missed_frames:
                    stale_ids.append(tid)
        for tid in stale_ids:
            del self.tracks[tid]

        # Register new tracks
        for d_idx in sorted(unmatched_det_indices):
            det = detections[d_idx]
            tid = self._next_id
            self._next_id += 1
            self.tracks[tid] = TrackedVehicle(
                track_id=tid,
                centroid=det.centroid,
                class_name=det.class_name,
                estimated_speed_mps=0.0,
                missed_frames=0,
            )

        active = [t for t in self.tracks.values() if t.missed_frames == 0]
        class_counts: dict[str, int] = {}
        for t in active:
            class_counts[t.class_name] = class_counts.get(t.class_name, 0) + 1

        moving_speeds = [t.estimated_speed_mps for t in active if t.estimated_speed_mps > 0.0]
        avg_speed = sum(moving_speeds) / len(moving_speeds) if moving_speeds else 0.0
        density_vpkm = len(active) / (self.segment_length_m / 1000.0)

        return FrameTrafficEstimate(
            frame_index=frame_index,
            vehicle_count=len(active),
            avg_speed_mps=round(avg_speed, 2),
            density_vpkm=round(density_vpkm, 2),
            class_counts=class_counts,
            tracks=active,
        )


def process_video_source(
    source: str | int,
    max_frames: int = 300,
    detector: YOLOVehicleDetector | None = None,
    tracker: VehicleTracker | None = None,
) -> list[FrameTrafficEstimate]:
    """Run YOLO detection + tracking on a recorded video file or webcam stream."""
    import cv2  # type: ignore[import-untyped]

    det = detector or YOLOVehicleDetector()
    trk = tracker or VehicleTracker()
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video source: {source}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    dt = 1.0 / max(1.0, fps)
    estimates: list[FrameTrafficEstimate] = []

    try:
        frame_idx = 0
        while frame_idx < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            detections = det.detect_frame(frame)
            estimates.append(trk.update(detections, dt_sec=dt, frame_index=frame_idx))
            frame_idx += 1
    finally:
        cap.release()

    return estimates
