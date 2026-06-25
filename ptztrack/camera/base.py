"""Camera-control backend interface.

A backend receives normalized :class:`~ptztrack.models.PanTiltZoom` drive commands
and is responsible for translating + transmitting them (or simulating them).
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from ..models import PanTiltZoom


@runtime_checkable
class CameraControl(Protocol):
    def drive(self, cmd: PanTiltZoom) -> None: ...
    def stop(self) -> None: ...
    def close(self) -> None: ...
