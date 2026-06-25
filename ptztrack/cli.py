"""Command-line entry point.

  python -m ptztrack sim                # closed-loop simulator, no hardware
  python -m ptztrack run --config config.toml   # real camera + capture card
"""

from __future__ import annotations

import argparse

from .camera.mock import MockCamera
from .config import Config, load
from .track.controller import TrackController
from .track.loop import TrackingLoop


def build_camera(cfg: Config):
    if cfg.camera.backend == "mock":
        return MockCamera()
    from .camera.aw import AWClient

    return AWClient(host=cfg.camera.host, scheme=cfg.camera.scheme)


def build_source(cfg: Config, camera):
    s = cfg.video.source
    if s == "synthetic":
        from .video.synthetic import SyntheticWorld

        return SyntheticWorld(camera, cfg.video.width, cfg.video.height)
    if s in ("capture", "file"):
        from .video.capture import OpenCVCapture

        return OpenCVCapture(cfg.video.device, cfg.video.width, cfg.video.height,
                             cfg.video.fps)
    raise SystemExit(f"unknown video.source: {s!r}")


def build_detector(cfg: Config):
    b = cfg.detect.backend
    if b == "synthetic":
        from .detect.synthetic import ColorBlobDetector

        det = ColorBlobDetector()
    elif b == "hog":
        from .detect.hog import HOGDetector

        det = HOGDetector(cfg.detect.min_score)
    elif b == "yolo":
        from .detect.yolo import YoloDetector

        det = YoloDetector(cfg.detect.model, cfg.detect.min_score, cfg.detect.classes)
    else:
        raise SystemExit(f"unknown detect.backend: {b!r}")

    if cfg.detect.scale_width > 0:
        from .detect.scale import ScalingDetector

        det = ScalingDetector(det, cfg.detect.scale_width)
    return det


def _make_loop(cfg: Config) -> TrackingLoop:
    camera = build_camera(cfg)
    source = build_source(cfg, camera)
    detector = build_detector(cfg)
    controller = TrackController(cfg.controller)
    return TrackingLoop(
        source, detector, controller, camera,
        aim_x=cfg.track.aim_x, aim_y=cfg.track.aim_y,
        target_mode=cfg.track.target_mode, lost_grace_s=cfg.track.lost_grace_s,
    )


def cmd_sim(args) -> None:
    # force the no-hardware closed-loop stack regardless of any config file
    cfg = load(args.config) if args.config else Config()
    cfg.camera.backend = "mock"
    cfg.video.source = "synthetic"
    cfg.detect.backend = "synthetic"
    loop = _make_loop(cfg)
    fw, fh = loop.source.width, loop.source.height

    def on_step(res) -> None:
        if res.target is None:
            print("subject: (lost)            cmd: stop")
            return
        ex = (res.target.cx / fw - cfg.track.aim_x) * 2.0
        ey = (res.target.cy / fh - cfg.track.aim_y) * 2.0
        bar = _bar(ex)
        print(f"offsetX={ex:+.3f} offsetY={ey:+.3f}  {bar}  "
              f"pan={res.command.pan:+.2f} tilt={res.command.tilt:+.2f}")

    print(f"Simulating closed-loop tracking ({fw}x{fh}). "
          f"offsetX should converge toward 0 as the camera centers the subject.\n")
    loop.run(hz=args.hz, max_steps=args.steps, on_step=on_step if args.verbose else None)
    print("\nsim complete.")


def _bar(ex: float, width: int = 21) -> str:
    """ASCII center-meter: marker position shows the subject's horizontal offset."""
    mid = width // 2
    pos = int(round(mid + ex * mid))
    pos = max(0, min(width - 1, pos))
    cells = ["-"] * width
    cells[mid] = "|"          # frame center
    cells[pos] = "#"          # subject
    return "[" + "".join(cells) + "]"


def cmd_run(args) -> None:
    cfg = load(args.config)
    loop = _make_loop(cfg)
    print(f"Tracking with {cfg.camera.backend} camera, {cfg.video.source} video, "
          f"{cfg.detect.backend} detector. Ctrl-C to stop.")
    try:
        loop.run(hz=cfg.track.loop_hz)
    except KeyboardInterrupt:
        print("\nstopping…")
    finally:
        loop.source.close()
        loop.camera.close()


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="ptztrack", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    ps = sub.add_parser("sim", help="run the no-hardware closed-loop simulator")
    ps.add_argument("--config", help="optional TOML to seed controller gains")
    ps.add_argument("--steps", type=int, default=200, help="number of loop steps")
    ps.add_argument("--hz", type=float, default=30.0, help="loop rate")
    ps.add_argument("--verbose", action="store_true", default=True)
    ps.set_defaults(func=cmd_sim)

    pr = sub.add_parser("run", help="track using a real camera + capture card")
    pr.add_argument("--config", default="config.toml", help="path to config.toml")
    pr.set_defaults(func=cmd_run)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
