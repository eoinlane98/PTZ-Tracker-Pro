"""Configuration loading (TOML, stdlib only).

A single ``config.toml`` describes the camera, the video source, the detector, and
the controller gains. See ``config.example.toml`` for an annotated template.
"""

from __future__ import annotations

import tomllib
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from .track.controller import ControllerConfig


@dataclass
class CameraConfig:
    backend: str = "aw"            # "aw" (real AW-UE150) or "mock"
    host: str = "192.168.0.10"     # camera IP (aw backend)
    scheme: str = "http"
    pan_locked: bool = False       # never send this head a pan move (tilt/zoom only)


@dataclass
class VideoConfig:
    source: str = "synthetic"      # "capture" | "file" | "rtsp" | "synthetic"
    device: str = "0"              # capture device index, file path, or rtsp:// URL
    width: int = 1280
    height: int = 720
    fps: float = 30.0


@dataclass
class DetectConfig:
    backend: str = "synthetic"     # "hog" | "yolo" | "synthetic"
    model: str = "yolov8n.pt"      # yolo weights (yolo backend)
    min_score: float = 0.4
    classes: list[int] = field(default_factory=lambda: [0])  # COCO 0 = person
    scale_width: int = 0           # detect on a frame downscaled to this width (0=off)
    pose_model: str = "yolov8n-pose.pt"   # keypoint model (backend="pose")
    imgsz: int = 0                 # inference size WHILE TRACKING (small = fast)
    # Inference size while SEARCHING (no subject). A subject who is small in frame — a
    # presenter seen from a wide shot — is simply not recognisable at a low imgsz, and the
    # tracker can never zoom in to help itself because it must detect them FIRST. Searching
    # costs nothing to do slowly (there is nobody to follow yet), so spend the pixels there.
    imgsz_acquire: int = 640
    # Lift the luma (CLAHE) before detection. A dark subject on a dark stage scores poorly;
    # measured on this rig it took a real presenter from 0.62 to 0.72.
    boost: bool = False


@dataclass
class TrackConfig:
    aim_x: float = 0.5             # desired subject position (fraction of frame)
    aim_y: float = 0.45            # slightly above center keeps a standing subject framed
    # Headroom: hold the space above the subject's head at this fraction of frame
    # height. When > 0 it *replaces* aim_y, deriving the aim point from the subject's
    # current size — so headroom stays correct as they walk closer/further or as
    # auto-zoom resizes them, which a fixed aim_y cannot do. 0 = off (use aim_y).
    headroom: float = 0.0
    # Cowboy/waist framing: hold the shot from the top of the head down to a cut line on
    # the body (0.42 = belly button), CROPPING the legs. Requires a pose detector: once
    # the body is cropped the box no longer measures the person, so the head-to-shoulder
    # distance is used as the scale instead. See track/framing.py.
    cowboy: bool = False
    cowboy_cut: float = 0.42
    # Footroom: the gap BELOW the subject's feet, as a fraction of frame height. Like
    # headroom, it is a stated rule — and the subject's size in frame is then DERIVED from
    # the two (size = 1 - headroom - footroom) rather than being an arbitrary constant.
    # Setting size directly is how you end up with a perfectly-headroomed subject stranded
    # in the top two-thirds with a third of the frame as empty floor.
    footroom: float = 0.0
    target_mode: str = "most_central"  # "largest" | "most_central" | "locked" | "group"
    # "group": frame everyone on stage as a pair/ensemble (union box) rather than
    # centering one person and pushing the others out of frame. Subjects separated from
    # the cluster by more than this fraction of frame width are left out (a lone crew
    # member at the edge can't drag the shot); >= 1.0 groups everything in the zone.
    group_max_gap: float = 0.5
    # A subject must be at least this fraction of the biggest subject's height to join
    # the group. People sharing a stage are at a similar depth and so look a similar
    # size. LOWER it for a big ensemble: the back rows are genuinely further away and
    # smaller, and a strict threshold would crop them out of their own group shot.
    group_min_rel_size: float = 0.5
    # tracking zone: only track subjects whose center is inside this rectangle
    # (fractions of frame: x0, y0, x1, y1). Use it to exclude foreground audience /
    # off-stage areas. Full frame = no restriction.
    roi: list[float] = field(default_factory=lambda: [0.0, 0.0, 1.0, 1.0])
    # ignore detections taller than this fraction of frame height (too-close
    # foreground people). 0 = no size limit.
    max_box_height: float = 0.0
    # pan/tilt soft limits: never drive past these normalized positions (-1..1, 0=center).
    # Full range [-1,1] = no limit. The tracker eases to a stop within limit_margin of a
    # bound. Position is estimated by integrating commands; limit_*_rate calibrate how
    # fast a full-speed command moves the (normalized) position per second.
    pan_limits: list[float] = field(default_factory=lambda: [-1.0, 1.0])
    tilt_limits: list[float] = field(default_factory=lambda: [-1.0, 1.0])
    limit_margin: float = 0.15
    # Zoom soft limits (normalized 0=wide .. 1=tele). Stops auto-zoom running to an
    # unusable extreme if it ever locks onto the wrong thing. (0.0, 1.0) = no limit.
    zoom_limits: list[float] = field(default_factory=lambda: [0.0, 1.0])
    limit_pan_rate: float = 0.6
    limit_tilt_rate: float = 0.5
    lost_grace_s: float = 0.6      # keep last command this long after losing subject
    loop_hz: float = 20.0          # control loop rate (<= ~25 per AW 40ms gap)
    # lead framing: shift the aim point this much per unit of subject velocity, so a
    # walking subject gets room ahead of them. 0 disables (centered framing).
    lead_gain: float = 0.0
    # detection can run slower than the control loop; the filter predicts in between.
    detect_hz: float = 0.0         # 0 = detect every control step
    filter_alpha: float = 0.5      # box-smoothing position gain (0..1)
    filter_beta: float = 0.2       # box-smoothing velocity gain
    # manual override: auto-pause tracking when the camera is driven manually (RP150)
    override_enabled: bool = False
    override_cooldown_s: float = 3.0   # resume this long after manual input stops
    override_poll_s: float = 0.25      # how often to query camera position (#PTD)
    override_pos_threshold: float = 0.01  # min normalized move to count as manual


@dataclass
class Config:
    camera: CameraConfig = field(default_factory=CameraConfig)
    video: VideoConfig = field(default_factory=VideoConfig)
    detect: DetectConfig = field(default_factory=DetectConfig)
    track: TrackConfig = field(default_factory=TrackConfig)
    controller: ControllerConfig = field(default_factory=ControllerConfig)


def _filter(cls, data: dict) -> dict:
    """Keep only keys that are real fields of dataclass ``cls`` (ignore extras)."""
    known = {f.name for f in fields(cls)}
    return {k: v for k, v in data.items() if k in known}


def load(path: str | Path) -> Config:
    """Load a Config from a TOML file; unknown keys are ignored, missing use defaults."""
    raw = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    return Config(
        camera=CameraConfig(**_filter(CameraConfig, raw.get("camera", {}))),
        video=VideoConfig(**_filter(VideoConfig, raw.get("video", {}))),
        detect=DetectConfig(**_filter(DetectConfig, raw.get("detect", {}))),
        track=TrackConfig(**_filter(TrackConfig, raw.get("track", {}))),
        controller=ControllerConfig(**_filter(ControllerConfig, raw.get("controller", {}))),
    )


def to_dict(cfg: Config) -> dict:
    return asdict(cfg)
