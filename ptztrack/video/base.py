"""Video-source interface: anything that yields BGR frames as numpy arrays."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

try:  # numpy is a runtime dep; keep the type import soft so the module imports anywhere
    import numpy as np

    Frame = "np.ndarray"
except Exception:  # pragma: no cover
    Frame = object  # type: ignore


@runtime_checkable
class VideoSource(Protocol):
    @property
    def width(self) -> int: ...
    @property
    def height(self) -> int: ...
    def read(self):  # -> np.ndarray | None  (None = end of stream / read failure)
        ...
    def close(self) -> None: ...
