"""Synthetic, closed-loop video source for offline development and tuning.

Renders a moving "subject" (a colored rectangle) on a plain background. The subject
has its own slow motion in world space; where it lands in the frame depends on the
(mock) camera's current pan/tilt/zoom, so driving the camera actually moves the
subject in frame — a real closed loop for validating the controller with no hardware.

Pair with :class:`ptztrack.detect.synthetic.ColorBlobDetector`, which finds the
rendered subject.
"""

from __future__ import annotations

import math

#: subject fill color in BGR (a saturated green the blob detector keys on)
SUBJECT_BGR = (40, 200, 40)


class SyntheticWorld:
    def __init__(self, camera, width: int = 1280, height: int = 720,
                 subject_speed: float = 0.05, pan_gain: float = 0.6) -> None:
        self._cam = camera               # object exposing .pan/.tilt/.zoom in [-1,1]/[0,1]
        self._w = width
        self._h = height
        self._speed = subject_speed      # world units per frame of self-motion
        self._gain = pan_gain            # pan units -> frame fraction
        self._t = 0.0

    @property
    def width(self) -> int:
        return self._w

    @property
    def height(self) -> int:
        return self._h

    def _subject_world(self) -> tuple[float, float]:
        # slow Lissajous wander in world space, in pan/tilt units (~[-0.6, 0.6])
        self._t += self._speed
        return 0.6 * math.sin(self._t), 0.4 * math.sin(self._t * 0.6)

    def read(self):
        import numpy as np
        import cv2

        wx, wy = self._subject_world()
        cam = self._cam
        # Where the subject lands in frame as the camera moves. Panning right
        # (cam.pan +) shifts the subject left, so subtract pan. Tilting up
        # (cam.tilt +, AW: 99=up) shifts the subject DOWN in frame, so add tilt.
        fx = 0.5 + (wx - getattr(cam, "pan", 0.0)) * self._gain
        fy = 0.5 + (wy + getattr(cam, "tilt", 0.0)) * self._gain
        zoom = getattr(cam, "zoom", 0.0)

        frame = np.full((self._h, self._w, 3), 60, dtype=np.uint8)  # gray bg
        bw = int(self._w * 0.10 * (1.0 + 1.5 * zoom))               # subject size
        bh = int(self._h * 0.28 * (1.0 + 1.5 * zoom))
        cx, cy = int(fx * self._w), int(fy * self._h)
        x1, y1 = cx - bw // 2, cy - bh // 2
        x2, y2 = x1 + bw, y1 + bh
        # only draw the visible portion (subject can be partly/fully out of frame)
        vx1, vy1 = max(0, x1), max(0, y1)
        vx2, vy2 = min(self._w, x2), min(self._h, y2)
        if vx2 > vx1 and vy2 > vy1:
            cv2.rectangle(frame, (vx1, vy1), (vx2, vy2), SUBJECT_BGR, -1)
        return frame

    def close(self) -> None:
        pass
