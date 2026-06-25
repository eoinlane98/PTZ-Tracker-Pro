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


def build_override(cfg: Config, camera):
    """Build a manual-override monitor if enabled and the camera can report position."""
    if not cfg.track.override_enabled:
        return None
    if not hasattr(camera, "query_position"):
        return None  # e.g. mock camera — nothing to poll
    from .track.override import OverrideMonitor

    return OverrideMonitor(
        camera.query_position,
        cooldown_s=cfg.track.override_cooldown_s,
        poll_s=cfg.track.override_poll_s,
        pos_threshold=cfg.track.override_pos_threshold,
    )


def _make_loop(cfg: Config) -> TrackingLoop:
    camera = build_camera(cfg)
    source = build_source(cfg, camera)
    detector = build_detector(cfg)
    controller = TrackController(cfg.controller)
    return TrackingLoop(
        source, detector, controller, camera,
        aim_x=cfg.track.aim_x, aim_y=cfg.track.aim_y,
        target_mode=cfg.track.target_mode, lost_grace_s=cfg.track.lost_grace_s,
        lead_gain=cfg.track.lead_gain, detect_hz=cfg.track.detect_hz,
        filter_alpha=cfg.track.filter_alpha, filter_beta=cfg.track.filter_beta,
        override=build_override(cfg, camera),
    )


def run_preview(loop: TrackingLoop, hz: float) -> None:
    """Drive the loop with a live OpenCV preview. Hotkeys: q quit, space/m toggle pause."""
    import time

    import cv2

    from .ui.preview import draw_overlay

    period = 1.0 / hz if hz > 0 else 0.0
    last = time.monotonic()
    fps = 0.0
    target_size = loop.controller.cfg.target_size
    print("preview: [q] quit   [space]/[m] toggle auto-track pause")
    try:
        while True:
            t0 = time.monotonic()
            res = loop.run_once()
            if res.frame is not None:
                dt = t0 - last
                last = t0
                if dt > 0:
                    fps = 0.9 * fps + 0.1 * (1.0 / dt)
                cv2.imshow("PTZ Tracker Pro",
                           draw_overlay(res.frame, res, fps, target_size))
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key in (ord(" "), ord("m")):
                    loop.enabled = not loop.enabled
            if period:
                slack = period - (time.monotonic() - t0)
                if slack > 0:
                    time.sleep(slack)
    finally:
        loop.camera.stop()
        cv2.destroyAllWindows()


def cmd_sim(args) -> None:
    # force the no-hardware closed-loop stack regardless of any config file
    cfg = load(args.config) if args.config else Config()
    cfg.camera.backend = "mock"
    cfg.video.source = "synthetic"
    cfg.detect.backend = "synthetic"
    loop = _make_loop(cfg)
    fw, fh = loop.source.width, loop.source.height

    target_size = cfg.controller.target_size

    def on_step(res) -> None:
        if res.target is None:
            print("subject: (lost)            cmd: stop")
            return
        ex = (res.target.cx / fw - cfg.track.aim_x) * 2.0
        ey = (res.target.cy / fh - cfg.track.aim_y) * 2.0
        line = (f"offsetX={ex:+.3f} offsetY={ey:+.3f}  {_bar(ex)}  "
                f"pan={res.command.pan:+.2f} tilt={res.command.tilt:+.2f}")
        if target_size > 0.0:
            size = res.target.h / fh
            line += f"  size={size:.2f}->{target_size:.2f} zoom={res.command.zoom:+.2f}"
        print(line)

    if getattr(args, "preview", False):
        run_preview(loop, args.hz)
        return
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


def cmd_eval(args) -> None:
    """Run the real detector + tracker over a video file → annotated video + metrics.

    Validates the detection half on real footage with no camera: detection runs every
    frame, the tracker computes the PTZ commands it *would* send, and each frame is
    annotated (box, reticle, drive meters) into an output video.
    """
    import time

    import cv2

    from .camera.mock import MockCamera
    from .track.controller import TrackController
    from .track.loop import TrackingLoop
    from .ui.preview import draw_overlay
    from .video.capture import OpenCVCapture
    from .video.resize import ResizingSource

    cfg = load(args.config) if args.config else Config()
    if args.detector:
        cfg.detect.backend = args.detector
    if cfg.detect.scale_width == 0:
        cfg.detect.scale_width = 640  # keep CPU detection real-time-ish

    inner = OpenCVCapture(args.input)
    fps = inner.fps or 24.0
    source = ResizingSource(inner, args.work_width)
    loop = TrackingLoop(
        source, build_detector(cfg), TrackController(cfg.controller), MockCamera(),
        aim_x=cfg.track.aim_x, aim_y=cfg.track.aim_y, target_mode=cfg.track.target_mode,
        lost_grace_s=cfg.track.lost_grace_s, lead_gain=cfg.track.lead_gain,
        detect_hz=0.0,  # detect every frame to measure raw detection capability
        filter_alpha=cfg.track.filter_alpha, filter_beta=cfg.track.filter_beta,
    )
    writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), fps,
                             (source.width, source.height))
    print(f"eval: {args.input} ({source.width}x{source.height} @ {fps:g}fps) "
          f"detector={cfg.detect.backend} -> {args.output}")

    total = detected = found = 0
    pans: list[float] = []
    t0 = time.monotonic()
    i = 0
    while True:
        res = loop.run_once(now=i / fps)
        if res.frame is None:
            break
        writer.write(draw_overlay(res.frame, res, None, cfg.controller.target_size))
        total += 1
        detected += int(res.detected)
        found += int(res.found)
        pans.append(res.command.pan)
        i += 1
        if args.max_frames and i >= args.max_frames:
            break
    writer.release()
    source.close()

    elapsed = time.monotonic() - t0
    jerk = max((abs(pans[k] - pans[k - 1]) for k in range(1, len(pans))), default=0.0)
    print("\n--- eval metrics ---")
    print(f"frames processed     : {total}")
    print(f"detection rate       : {detected}/{total} "
          f"({100 * detected / total:.0f}%)" if total else "n/a")
    print(f"active-track rate     : {found}/{total} "
          f"({100 * found / total:.0f}%)" if total else "n/a")
    print(f"processing speed     : {total / elapsed:.1f} fps "
          f"({elapsed:.1f}s for {total} frames)")
    print(f"max pan jerk/frame    : {jerk:.3f}")
    print(f"\nwrote annotated video: {args.output}")


def cmd_run(args) -> None:
    cfg = load(args.config)
    loop = _make_loop(cfg)
    ovr = "on" if loop.override is not None else "off"
    print(f"Tracking with {cfg.camera.backend} camera, {cfg.video.source} video, "
          f"{cfg.detect.backend} detector (manual-override: {ovr}). Ctrl-C to stop.")
    try:
        if args.preview:
            run_preview(loop, cfg.track.loop_hz)
        else:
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
    ps.add_argument("--preview", action="store_true",
                    help="show the simulator in a live preview window")
    ps.add_argument("--verbose", action="store_true", default=True)
    ps.set_defaults(func=cmd_sim)

    pr = sub.add_parser("run", help="track using a real camera + capture card")
    pr.add_argument("--config", default="config.toml", help="path to config.toml")
    pr.add_argument("--preview", action="store_true",
                    help="show a live preview window with overlay + hotkeys")
    pr.set_defaults(func=cmd_run)

    pe = sub.add_parser("eval", help="run detector+tracker over a video file (no camera)")
    pe.add_argument("--input", required=True, help="input video file")
    pe.add_argument("--output", default="eval_annotated.mp4", help="annotated output mp4")
    pe.add_argument("--config", help="optional config.toml (detector, gains, framing)")
    pe.add_argument("--detector", choices=["hog", "yolo"], help="override detect backend")
    pe.add_argument("--work-width", type=int, default=1280,
                    help="downscale frames to this width for processing/output")
    pe.add_argument("--max-frames", type=int, default=0, help="stop after N frames (0=all)")
    pe.set_defaults(func=cmd_eval)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
