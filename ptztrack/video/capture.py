"""Capture-card / file / stream video source via OpenCV (Option B: SDI->capture card).

``device`` may be a capture device index ("0", "1", ...) for a UVC/HDMI/SDI capture
card, or a file path / RTSP-RTMP URL. We request the configured resolution; the loop
reads the actual frame size back from :attr:`width`/:attr:`height`.
"""

from __future__ import annotations


class OpenCVCapture:
    def __init__(self, device: str = "0", width: int = 1280, height: int = 720,
                 fps: float = 30.0) -> None:
        import cv2  # lazy: only needed when actually capturing

        src: object = int(device) if str(device).isdigit() else device
        self._cap = cv2.VideoCapture(src)
        if width:
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        if height:
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if fps:
            self._cap.set(cv2.CAP_PROP_FPS, fps)
        if not self._cap.isOpened():
            raise RuntimeError(f"could not open video device/source: {device!r}")
        self._w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or width
        self._h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or height
        self._fps = float(self._cap.get(cv2.CAP_PROP_FPS)) or fps

    @property
    def width(self) -> int:
        return self._w

    @property
    def height(self) -> int:
        return self._h

    @property
    def fps(self) -> float:
        return self._fps

    def read(self):
        ok, frame = self._cap.read()
        return frame if ok else None

    def close(self) -> None:
        self._cap.release()
