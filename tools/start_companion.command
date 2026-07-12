#!/bin/bash
# Double-click this file to start the PTZ Tracker Companion control server.
#
# Why not a background LaunchAgent? macOS "Local Network" privacy blocks background
# daemons from reaching the camera LAN (they can't show the permission prompt). Running
# from Terminal works: the first time it accesses the LAN, macOS asks to Allow Local
# Network access for Terminal — click Allow, and it works from then on.
#
# Auto-start at login: System Settings > General > Login Items > "+" > add this file.
#
# The server listens on http://localhost:8000  — point your Companion buttons there.
# Leave this Terminal window open while using the cameras; close it (or Ctrl-C) to stop.

cd "$(dirname "$0")/.." || exit 1          # -> repo root (this script lives in tools/)
echo "Starting PTZ Companion control server on http://localhost:8000"
echo "(arming cameras takes ~1 minute; keep this window open. Ctrl-C to stop.)"
exec ./.venv312/bin/python tools/companion_server.py
