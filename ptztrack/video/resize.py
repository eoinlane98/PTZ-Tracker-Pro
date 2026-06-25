"""Wrap a video source to downscale frames to a working resolution.

A 4K capture is far too heavy to run detection on per frame (especially CPU-only),
and there's no benefit — locating a person doesn't need 4K. This wraps any source and
returns frames resized to a target width (aspect preserved, even dimensions for video
encoders), reporting the working size as its own width/height so the rest of the
pipeline operates in those coordinates.
"""

from __future__ import annotations


def fit_size(iw: int, ih: int, target_width: int) -> tuple[int, int]:
    """Working size for an iw×ih source at ``target_width`` (aspect kept, even dims).

    Never upscales: if the source is already narrower than the target, keep it.
    """
    if not iw or not ih or target_width <= 0 or iw <= target_width:
        w, h = iw, ih
    else:
        w = target_width
        h = round(ih * target_width / iw)
    return (w - (w % 2), h - (h % 2))  # even dimensions for codecs


class ResizingSource:
    def __init__(self, inner, target_width: int) -> None:
        self._inner = inner
        self._w, self._h = fit_size(inner.width, inner.height, target_width)

    @property
    def width(self) -> int:
        return self._w

    @property
    def height(self) -> int:
        return self._h

    def read(self):
        frame = self._inner.read()
        if frame is None:
            return None
        if frame.shape[1] != self._w or frame.shape[0] != self._h:
            import cv2

            frame = cv2.resize(frame, (self._w, self._h))
        return frame

    def close(self) -> None:
        self._inner.close()
