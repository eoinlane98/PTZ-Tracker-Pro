"""The tracking loop: wire a video source, detector, controller, and camera together.

Each control step: read a frame, run detection *if due* (detection can run slower
than the control loop), feed any detection into the alpha-beta filter, then take the
filter's smoothed/predicted subject estimate, bias the aim for lead framing, and drive
the camera (PID + velocity feedforward). Between detections the filter predicts the
subject forward, so control stays smooth at full rate and brief occlusions are coasted
through. A manual override (operator on the RP150) suspends driving entirely.

``run_once`` is a single deterministic step with an injectable clock — testable with
no camera, video, or wall clock.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from ..models import Box, FrameError, PanTiltZoom
from .controller import TrackController
from .filter import AlphaBetaTracker
from .limits import ramp_axis, soft_limit
from . import framing, reid
from .floor import FloorCal, filter_on_floor
from .select import StickyGroup, filter_candidates, keep_lock, pick_target


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _boost(frame):
    """Lift the luma before detection — a dark subject on a dark stage scores poorly.

    Measured on the live rig: a presenter in dark clothing went from 0.62 to 0.72. Costs a
    couple of milliseconds and only affects what the DETECTOR sees, not the output shot.
    """
    import cv2

    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


@dataclass
class StepResult:
    target: Box | None          # smoothed/predicted subject box fed to the controller
    command: PanTiltZoom
    found: bool                 # do we currently have an active track?
    manual: bool = False
    frame: object = None
    velocity: tuple[float, float] = (0.0, 0.0)
    aim: tuple[float, float] = (0.5, 0.5)
    detected: bool = False      # was a fresh detection made on this step?
    # Every in-zone candidate from the last detection, not just the chosen one. Lets a
    # UI offer "follow *that* person" — no selection heuristic can decide which of three
    # people on a stage the operator actually wants.
    candidates: list = field(default_factory=list)


class TrackingLoop:
    def __init__(self, source, detector, controller: TrackController, camera, *,
                 aim_x: float = 0.5, aim_y: float = 0.45, headroom: float = 0.0,
                 footroom: float = 0.0, slack_above: float = 0.35,
                 target_mode: str = "most_central", group_max_gap: float = 0.5,
                 group_min_rel_size: float = 0.5,
                 lost_grace_s: float = 0.6,
                 lead_gain: float = 0.0, detect_hz: float = 0.0,
                 filter_alpha: float = 0.5, filter_beta: float = 0.2,
                 roi: tuple[float, float, float, float] | None = None,
                 max_box_height: float = 0.0,
                 pan_limits: tuple[float, float] = (-1.0, 1.0),
                 tilt_limits: tuple[float, float] = (-1.0, 1.0),
                 limit_margin: float = 0.15,
                 limit_pan_rate: float = 0.6, limit_tilt_rate: float = 0.5,
                 zoom_limits: tuple[float, float] = (0.0, 1.0),
                 cowboy: bool = False, cowboy_cut: float = framing.CUT_NAVEL,
                 imgsz_track: int = 0, imgsz_acquire: int = 0, boost: bool = False,
                 reid_min_score: float = 0.55, reid_appearance_w: float = 0.65,
                 reid_search: float = 0.5,
                 read_position=None, read_zoom=None, limit_poll_s: float = 0.3,
                 floor_cal: FloorCal | None = None,
                 override=None, clock=time.monotonic) -> None:
        self.source = source
        self.detector = detector
        self.controller = controller
        self.camera = camera
        self.aim_x = aim_x
        self.aim_y = aim_y
        self.target_mode = target_mode
        self.group_max_gap = group_max_gap
        self.group_min_rel_size = group_min_rel_size
        self.headroom = headroom
        self.footroom = footroom
        self.slack_above = slack_above   # share of unfillable height given to sky
        self.lost_grace_s = lost_grace_s
        self.lead_gain = lead_gain
        self.roi = roi
        self.max_box_height = max_box_height
        self.pan_limits = pan_limits
        self.tilt_limits = tilt_limits
        self.limit_margin = limit_margin
        # Which way the REPORTED position moves for a positive drive (see soft_limit).
        # Only applies to the real position; the integrated fallback is drive-aligned.
        self.pan_dir = 1.0
        self.tilt_dir = 1.0
        self.limit_pan_rate = limit_pan_rate
        self.limit_tilt_rate = limit_tilt_rate
        self.zoom_limits = zoom_limits
        self._limits_active = (pan_limits != (-1.0, 1.0) or tilt_limits != (-1.0, 1.0)
                               or zoom_limits != (0.0, 1.0))
        # Soft limits work off the camera's REAL reported position when we can read it.
        # Integrating our own commands (the fallback) drifts badly: the AW speed curve is
        # very non-linear, so a single limit_*_rate cannot model it, and the error
        # accumulates over a show until the limits guard the wrong place.
        self.read_position = read_position
        self.read_zoom = read_zoom
        self._limit_poll_s = limit_poll_s
        self._last_limit_poll: float | None = None
        self._real_pt: tuple[float, float] | None = None
        self._real_zoom: float | None = None
        # Floor constraint: rejects detections that are not standing on the stage floor
        # (i.e. people shown on an LED wall). None or uncalibrated = no filtering at all.
        self.floor_cal = floor_cal
        # Overview stage gate: callable(boxes, fw, fh, real_pt, real_zoom) -> boxes that
        # someone the overview camera has on the stage accounts for. None = not linked.
        self.stage_gate = None
        self._est_pan = 0.0   # normalized position estimate for soft limits
        self._est_tilt = 0.0
        self.override = override
        self.clock = clock
        self.enabled = True
        self._detect_period = 1.0 / detect_hz if detect_hz > 0 else 0.0

        self.filter = AlphaBetaTracker(filter_alpha, filter_beta)
        # Group mode keeps its membership between detections — see StickyGroup.
        self._group = StickyGroup()
        self._locked: Box | None = None
        self._last_seen: float | None = None
        self._last_detect_t: float | None = None
        self._last_size: tuple[float, float, float] = (0.0, 0.0, 1.0)
        self._last_step: float | None = None
        self._candidates: list[Box] = []
        self.reid_min_score = reid_min_score
        self.reid_appearance_w = reid_appearance_w
        self.reid_search = reid_search
        self.imgsz_track = imgsz_track       # small: fast, for a subject already filling frame
        self.imgsz_acquire = imgsz_acquire   # large: sensitive, to FIND a small/dark subject
        self.boost = boost
        self.cowboy = cowboy          # frame head-to-cut (crops the body) rather than whole
        self.cowboy_cut = cowboy_cut
        self._shoulder_span: float | None = None   # scale ruler from the last detection
        self._lock_desc = None      # appearance of the person we were told to follow
        self.lock_score = 0.0       # confidence in the current match (for the UI)

    def lock_on(self, box: Box) -> None:
        """Follow this specific person. Their appearance is captured on the next frame."""
        self._locked = box
        self._lock_desc = None
        self.lock_score = 0.0
        self.target_mode = "locked"

    def release_lock(self) -> None:
        self._locked = None
        self._lock_desc = None
        self.lock_score = 0.0
        self._group.reset()

    def _select(self, boxes: list[Box], fw: int, fh: int, frame=None) -> Box | None:
        if self.target_mode == "locked" and frame is not None:
            # Capture the appearance of the person the operator picked.
            if self._lock_desc is None and self._locked is not None:
                self._lock_desc = reid.descriptor(frame, self._locked)
            if self._lock_desc is not None:
                # Where the filter thinks our subject is. None once the track has lapsed
                # (occluded, or off frame) — then re-id runs on appearance alone, which is
                # what lets us pick them up again wherever they reappear.
                predicted = None
                if self.filter.initialized and self._last_seen is not None:
                    px, py = self.filter.estimate()
                    predicted = (px * fw, py * fh)
                pick, score = reid.match(
                    boxes, self._lock_desc, frame, fw, predicted,
                    min_score=self.reid_min_score,
                    appearance_w=self.reid_appearance_w,
                    search=self.reid_search)
                self.lock_score = score
                if pick is not None:
                    # Only adapt the descriptor when we are sure — an appearance model that
                    # updates on a shaky match drifts onto the wrong person one frame at a
                    # time, which is precisely what we are trying to prevent.
                    if score >= self.reid_min_score + 0.15:
                        self._lock_desc = reid.blend(
                            self._lock_desc, reid.descriptor(frame, pick))
                # None => nobody here is confidently our subject. Follow NOBODY rather than
                # snapping to a stranger; the filter coasts and we re-acquire on appearance.
                return pick
        return self._select_geometric(boxes, fw, fh)

    def _select_geometric(self, boxes: list[Box], fw: int, fh: int) -> Box | None:
        if self.target_mode == "locked" and self._locked is not None:
            cont = keep_lock(self._locked, boxes)
            if cont is not None:
                return cont
        if self.target_mode == "group":
            return self._group.update(boxes, fw, self.group_max_gap,
                                      self.group_min_rel_size)
        return pick_target(boxes, fw, fh, mode=self.target_mode,
                           aim_x=self.aim_x, aim_y=self.aim_y,
                           group_max_gap=self.group_max_gap,
                           group_min_rel_size=self.group_min_rel_size)

    def _suspend(self) -> None:
        self.controller.reset()
        self.filter.reset()
        self._locked = None
        self._group.reset()

    def _poll_real(self, now: float) -> None:
        """Refresh the cached real pan/tilt/zoom, at most once per poll interval.

        Extracted from the limit check because the floor guard needs the same telemetry
        and the two must not poll the camera twice per step — the AW head enforces a
        minimum gap between requests, and doubling the query rate steals from it.
        """
        if self.read_position is None:
            return
        if (self._last_limit_poll is not None
                and (now - self._last_limit_poll) < self._limit_poll_s):
            return
        self._last_limit_poll = now
        pos = self.read_position()
        if pos is not None:
            self._real_pt = pos
        if self.read_zoom is not None:
            z = self.read_zoom()
            if z is not None:
                self._real_zoom = z

    def _limit_position(self, now: float, dt: float, cmd: PanTiltZoom) -> tuple[float, float]:
        """Camera pan/tilt for the limit check — real position if we can read it.

        Falls back to integrating our own commands, which is only a rough guide: the AW
        speed curve is steeply non-linear, so no single ``limit_*_rate`` models it and the
        error accumulates. Reading ``#PTD`` keeps the guard honest over a long show.
        """
        if self.read_position is not None:
            self._poll_real(now)
            if self._real_pt is not None:
                return self._real_pt
        self._est_pan = _clamp(self._est_pan + cmd.pan * self.limit_pan_rate * dt, -1.0, 1.0)
        self._est_tilt = _clamp(self._est_tilt + cmd.tilt * self.limit_tilt_rate * dt,
                                -1.0, 1.0)
        return self._est_pan, self._est_tilt

    def _drive(self, cmd: PanTiltZoom, dt: float) -> PanTiltZoom:
        """Apply soft limits, send to the camera. Returns the command actually sent."""
        if self._limits_active:
            now = self.clock()
            pan_pos, tilt_pos = self._limit_position(now, dt, cmd)
            real = self.read_position is not None and self._real_pt is not None
            cmd = soft_limit(cmd, pan_pos, tilt_pos,
                             self.pan_limits, self.tilt_limits, self.limit_margin,
                             self.pan_dir if real else 1.0,
                             self.tilt_dir if real else 1.0)
            if self._real_zoom is not None and self.zoom_limits != (0.0, 1.0):
                zlo, zhi = self.zoom_limits
                cmd = PanTiltZoom(cmd.pan, cmd.tilt,
                                  ramp_axis(cmd.zoom, self._real_zoom, zlo, zhi,
                                            self.limit_margin))
        self.camera.drive(cmd)
        return cmd

    def _detection_due(self, now: float) -> bool:
        return (self._detect_period <= 0.0 or self._last_detect_t is None
                or (now - self._last_detect_t) >= self._detect_period)

    def run_once(self, now: float | None = None) -> StepResult:
        now = self.clock() if now is None else now
        dt = 0.0 if self._last_step is None else max(0.0, now - self._last_step)
        self._last_step = now

        manual = self.override.observe(now, self.controller._last) if self.override else False
        frame = self.source.read()
        fw, fh = self.source.width, self.source.height

        # Run detection only when due (lets it run slower than the control loop).
        detected: Box | None = None
        if frame is not None and self._detection_due(now):
            # Trade resolution for speed depending on what we are doing. Searching needs
            # SENSITIVITY: a presenter seen from a wide shot is only a few dozen pixels tall
            # and simply is not recognisable at a low imgsz — and the tracker cannot zoom in
            # to help itself, because it has to detect them first. Searching is also when we
            # can afford to be slow (there is nobody to follow yet). Once locked on, the
            # subject fills the frame and speed matters more than sensitivity.
            have_subject = (self._last_seen is not None
                            and (now - self._last_seen) <= self.lost_grace_s)
            if self.imgsz_acquire and hasattr(self.detector, "imgsz"):
                self.detector.imgsz = (self.imgsz_track if have_subject
                                       else self.imgsz_acquire)
            det_frame = _boost(frame) if self.boost else frame
            boxes = filter_candidates(self.detector.detect(det_frame), fw, fh,
                                      roi=self.roi, max_h=self.max_box_height)
            # Everything the detector found stays in _candidates, because click-to-follow
            # is the operator saying "that one" and must be able to override this guard —
            # if the floor line is ever miscalibrated, they can still pick a real person.
            self._candidates = boxes
            # Automatic selection only sees subjects standing on the stage floor. A face
            # on the LED wall is a perfectly good detection; it just isn't a person here.
            if self.floor_cal is not None and self.floor_cal.usable:
                self._poll_real(now)
                cam_tilt = self._real_pt[1] if self._real_pt is not None else None
                boxes = filter_on_floor(boxes, fh, cam_tilt, self._real_zoom,
                                        self.floor_cal)
            # Linked to the overview: only people it has standing on the stage. Like the
            # floor guard, this narrows automatic selection only — click-to-follow still
            # sees every candidate above.
            if self.stage_gate is not None:
                self._poll_real(now)
                boxes = self.stage_gate(boxes, fw, fh, self._real_pt, self._real_zoom)
            detected = self._select(boxes, fw, fh, frame)
            if detected is not None:
                if self.cowboy:
                    span = framing.shoulder_span(detected, fh)
                    if span is not None:
                        self._shoulder_span = span
                dt_det = dt if self._last_detect_t is None else max(1e-3, now - self._last_detect_t)
                self.filter.update(detected.cx / fw, detected.cy / fh, dt_det)
                self._last_seen = now
                self._last_size = (detected.w, detected.h, detected.score)
                self._locked = detected
            self._last_detect_t = now

        # Suspended: human is driving (override) or explicitly paused — send nothing.
        if manual or not self.enabled:
            self._suspend()
            return StepResult(target=None, command=PanTiltZoom(0.0, 0.0, 0.0),
                              found=False, manual=manual, frame=frame,
                              aim=(self.aim_x, self.aim_y), detected=detected is not None,
                              candidates=list(self._candidates))

        # Predict the estimate forward every control step (smooth between detections).
        self.filter.predict(dt)
        have_track = (
            self.filter.initialized and self._last_seen is not None
            and (now - self._last_seen) <= self.lost_grace_s
        )

        if have_track:
            px, py = self.filter.estimate()
            w, h, score = self._last_size
            est = Box(px * fw - w / 2, py * fh - h / 2, w, h, score)
            vx, vy = self.filter.velocity()
            # Headroom mode: put the subject's HEAD a fixed distance below the top of
            # frame, so the aim point follows their size. A fixed aim_y centres the
            # *box*, so headroom drifts as the subject grows or shrinks (walking
            # downstage, or auto-zoom resizing them); deriving it from the box height
            # holds the gap above their head constant.
            base_y = (self.headroom + (h / fh) / 2.0) if self.headroom > 0.0 else self.aim_y
            # Vertical slack: what to do when the subject CANNOT fill the frame.
            # A wide ensemble is limited by the width of the frame, not its height, so the
            # zoom stops with the subject still short of the height we asked for. Pinning
            # their heads at the headroom then dumps every bit of that leftover height on
            # the floor below them — a line of people riding the top of frame over a sea of
            # carpet. Only when there IS slack, share it: most below (a shot wants more
            # floor than sky), some above. A subject who fills the frame has no slack, so
            # this does nothing to them and the headroom they were framed with is exact.
            if self.headroom > 0.0 and self.footroom > 0.0:
                slack = 1.0 - self.headroom - self.footroom - (h / fh)
                if slack > 0.0:
                    base_y += slack * self.slack_above
            aim_x = _clamp(self.aim_x - self.lead_gain * vx, 0.15, 0.85)
            aim_y = _clamp(base_y - self.lead_gain * vy, 0.15, 0.85)
            err = FrameError.from_box(est, fw, fh, aim_x, aim_y)
            if self.cowboy and self._shoulder_span is not None:
                # Zoom on the head-to-shoulder ruler, not box height: in a shot that crops
                # the body the box bottom IS the frame edge, so box height measures the
                # frame, not the person, and the zoom law would chase its own tail.
                err = FrameError(err.ex, err.ey, self._shoulder_span)
            cmd = self.controller.update(err, dt, vel=(vx, vy))
            # Headroom guard: never zoom further IN while the subject's head is riding the
            # top of frame. Tilt needs a dead-zone (without one it bobs on every step a
            # presenter takes), but zooming in grows the subject faster than that dead-zone
            # lets tilt respond — so the head climbs out of frame and gets cropped. Holding
            # the zoom lets tilt catch up. A slightly loose shot always beats a cropped head.
            if self.headroom > 0.0 and cmd.zoom > 0.0 and (est.y / fh) < self.headroom * 0.6:
                cmd = PanTiltZoom(cmd.pan, cmd.tilt, 0.0)
            cmd = self._drive(cmd, dt)
            return StepResult(target=est, command=cmd, found=True, frame=frame,
                              velocity=(vx, vy), aim=(aim_x, aim_y),
                              detected=detected is not None,
                              candidates=list(self._candidates))

        # Lost beyond the grace window: coast to a stop and clear the track.
        cmd = self.controller.coast_to_stop()
        self.filter.reset()
        self._locked = None
        self._group.reset()
        cmd = self._drive(cmd, dt)
        return StepResult(target=None, command=cmd, found=False, frame=frame,
                          aim=(self.aim_x, self.aim_y), detected=detected is not None,
                          candidates=list(self._candidates))

    def run(self, hz: float = 20.0, max_steps: int | None = None, on_step=None) -> None:
        period = 1.0 / hz if hz > 0 else 0.0
        steps = 0
        try:
            while max_steps is None or steps < max_steps:
                t0 = time.monotonic()
                result = self.run_once()
                if on_step is not None:
                    on_step(result)
                steps += 1
                if period:
                    slack = period - (time.monotonic() - t0)
                    if slack > 0:
                        time.sleep(slack)
        finally:
            self.camera.stop()
