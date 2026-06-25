"""Detector interface: a frame in, a list of subject boxes out."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from ..models import Box


@runtime_checkable
class Detector(Protocol):
    def detect(self, frame) -> list[Box]:
        """Return subject bounding boxes (pixel coords) found in ``frame``."""
        ...
