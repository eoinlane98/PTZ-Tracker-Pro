"""ptztrack — auto-tracking for Panasonic AW-series PTZ cameras.

Closed loop: ingest video → detect subject → measure how far the subject is from
frame center → PID controller → send AW pan/tilt/zoom speed commands to re-center.
The video source, the detector, and the camera-control backend are each pluggable.
"""

__version__ = "0.0.1"
