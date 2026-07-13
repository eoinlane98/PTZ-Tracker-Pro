"""Manual-override handling: auto-pause auto-tracking when a human takes control.

Panasonic AW cameras are last-command-wins, so if an operator drives the camera from
an AW-RP150 (or the web GUI) while auto-tracking is running, the two fight. The fix:
notice that the camera's *actual* pan/tilt position changed when we did **not** command
motion, infer a manual takeover, and suspend tracking for a cooldown — during which we
send nothing, leaving the operator in full control. Tracking resumes automatically a
few seconds after manual input stops.

Position comes from the camera's ``#PTD`` query (see ``camera/aw.py``), normalized to
[-1, 1] with 0 = center. The decision logic here is pure and unit-tested; the polling
cadence and camera I/O live in :class:`OverrideMonitor`.
"""

from __future__ import annotations

import math
from collections.abc import Callable


class ManualOverride:
    """Latching 'manual is active' state with a cooldown after the last trigger."""

    def __init__(self, cooldown_s: float = 3.0) -> None:
        self.cooldown_s = cooldown_s
        self._until: float | None = None

    def trigger(self, now: float) -> None:
        self._until = now + self.cooldown_s

    def release(self) -> None:
        self._until = None

    def active(self, now: float) -> bool:
        return self._until is not None and now < self._until


def manual_motion_detected(cmd_pan: float, cmd_tilt: float, pos_delta: float, *,
                           cmd_deadband: float = 0.02,
                           pos_threshold: float = 0.01) -> bool:
    """True when the camera moved while we intended to hold still.

    We only flag motion that happens while *our* command is within the dead-band
    (i.e. we asked the head to hold): if the position still shifts beyond
    ``pos_threshold``, someone else is driving. While we are actively commanding a
    move we expect position to change, so we don't flag that.
    """
    holding = abs(cmd_pan) < cmd_deadband and abs(cmd_tilt) < cmd_deadband
    return holding and pos_delta > pos_threshold


class OverrideMonitor:
    """Polls camera position on a cadence and trips a :class:`ManualOverride`.

    ``read_position`` returns the camera's normalized (pan, tilt) in [-1, 1], or None
    if unavailable. Wire it to ``AWClient.query_position``. Designed to be cheap: it
    only polls every ``poll_s`` seconds so the position query doesn't crowd out drive
    commands on the 40 ms-gap-limited head.
    """

    def __init__(self, read_position: Callable[[], tuple[float, float] | None],
                 cooldown_s: float = 3.0, poll_s: float = 0.25,
                 pos_threshold: float = 0.01) -> None:
        self.override = ManualOverride(cooldown_s)
        self._read = read_position
        self._poll_s = poll_s
        self._pos_threshold = pos_threshold
        self._last_poll: float | None = None
        self._last_pos: tuple[float, float] | None = None
        self._suspended = False

    def suspend(self) -> None:
        """Stop watching: WE are about to move the head by absolute recall.

        This monitor infers "someone else is driving" from motion that happens while our
        DRIVE command is in the dead-band. An absolute recall (#APS, used for homing and
        shot recall) moves the head without any drive command at all — which looks exactly
        like an operator on the RP150, and the camera would flag itself as taken while
        obediently executing its own homing move.
        """
        self._suspended = True

    def resume(self) -> None:
        """Watch again, re-baselining first.

        _last_pos is stale by however far the recall travelled. Comparing against it would
        produce one enormous delta and trip the override the instant we start watching —
        the same false positive, just deferred. Drop the baseline and take a fresh one.
        """
        self._suspended = False
        self._last_pos = None

    def active(self, now: float) -> bool:
        return self.override.active(now)

    def observe(self, now: float, last_cmd) -> bool:
        """Poll position if due; trigger override on uncommanded motion. Returns active."""
        if self._suspended:
            return self.override.active(now)
        if self._last_poll is None or (now - self._last_poll) >= self._poll_s:
            self._last_poll = now
            pos = self._read()
            if pos is not None:
                if self._last_pos is not None:
                    delta = math.dist(pos, self._last_pos)
                    if manual_motion_detected(last_cmd.pan, last_cmd.tilt, delta,
                                              pos_threshold=self._pos_threshold):
                        self.override.trigger(now)
                self._last_pos = pos
        return self.override.active(now)
