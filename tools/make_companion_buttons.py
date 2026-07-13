"""Generate a Companion import file with the PTZ buttons and the variables they need.

Companion will not create a custom variable over HTTP — setting one that doesn't exist just
returns "Unknown name". So the buttons and the variables have to arrive together, and the
only channel that carries both is an import file.

This does NOT write to Companion's database. Companion holds db.sqlite open while it runs,
and that database is a live show config (200+ buttons across a dozen real event pages) —
not something to hand-edit under a running process. Instead we fetch Companion's own export,
add to it, and hand back a file to import through the UI, which is the supported path.

    ./.venv312/bin/python tools/make_companion_buttons.py
    -> ptz_buttons.companionconfig     (import in Companion: Settings -> Import/Export)

The output is your CURRENT config plus the additions, so a full import loses nothing.
"""
from __future__ import annotations

import gzip
import io
import json
import sys
import urllib.request

COMPANION = "http://localhost:8000"
SERVER = "http://localhost:8765"
OUT = "ptz_buttons.companionconfig"

# Cameras, in the order they sit on the deck. The labels are the operator's, not the IPs:
# he calls .10 "Cam 6". Getting this wrong puts the right button on the wrong camera.
CAMS = [("Cam 1", "15"), ("Cam 2", "14"), ("Cam 3", "22"), ("Cam 4", "12"), ("Cam 6", "10")]

PTZ_PAGE = "12"
SHOT_PAGE = "13"

WHITE, BLACK = 16777215, 0
MODE_COLORS = {                      # so a glance at the deck tells you how each cam frames
    "SOLO":   0x1F3A93,
    "GROUP":  0x145A32,
    "CROWD":  0xB9770E,
    "COWBOY": 0x6C3483,
}
GREEN, AMBER, RED = 0x00A651, 0xB9770E, 0xCC2200

_n = [0]


def uid(prefix: str = "ptz") -> str:
    _n[0] += 1
    return f"{prefix}_{_n[0]:04d}"


def fetch(path: str) -> dict:
    req = urllib.request.Request(COMPANION + path, headers={"Accept-Encoding": "gzip"})
    with urllib.request.urlopen(req, timeout=30) as r:
        raw = r.read()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    return json.loads(raw)


def style(text: str, bg: int = BLACK, color: int = WHITE) -> dict:
    return {"text": text, "textExpression": False, "size": "auto", "png64": None,
            "alignment": "center:center", "pngalignment": "center:center",
            "color": color, "bgcolor": bg, "show_topbar": "default"}


def get_action(http_id: str, url: str) -> dict:
    return {"id": uid("act"), "definitionId": "get", "connectionId": http_id,
            "options": {"url": url, "header": "", "jsonResultDataVariable": "",
                        "result_stringify": True, "statusCodeVariable": ""},
            "type": "action"}


def when(var: str, value: str, bg: int, color: int = WHITE) -> dict:
    """Colour the button when a custom variable holds this value."""
    return {"id": uid("fb"), "definitionId": "variable_value", "connectionId": "internal",
            "options": {"variable": f"custom:{var}", "op": "eq", "value": value},
            "type": "feedback", "style": {"color": color, "bgcolor": bg},
            "isInverted": False, "children": {}}


def button(text: str, http_id: str, urls: list[str], feedbacks: list | None = None,
           bg: int = BLACK) -> dict:
    return {
        "type": "button",
        "style": style(text, bg),
        "options": {"rotaryActions": False, "stepAutoProgress": True},
        "feedbacks": feedbacks or [],
        "steps": {"0": {"action_sets": {"down": [get_action(http_id, u) for u in urls],
                                        "up": []},
                        "options": {"runWhileHeld": []}}},
    }


def main() -> int:
    try:
        cfg = fetch("/int/export/full")
    except Exception as e:
        print(f"could not reach Companion at {COMPANION}: {e}")
        return 1
    if cfg.get("type") != "full":
        print(f"unexpected export type: {cfg.get('type')}")
        return 1

    # The Generic HTTP connection the existing buttons already drive the server through.
    http_id = None
    for iid, inst in cfg["instances"].items():
        if inst.get("instance_type") in ("generic-http", "http"):
            http_id = iid
            break
    if http_id is None:                        # fall back: whatever page 12 already uses
        for row in cfg["pages"][PTZ_PAGE]["controls"].values():
            for b in row.values():
                for st in (b.get("steps") or {}).values():
                    for a in st.get("action_sets", {}).get("down", []):
                        if SERVER.split("//")[1].split(":")[0] in json.dumps(a.get("options", {})):
                            http_id = a["connectionId"]
    if http_id is None:
        print("could not find the Generic HTTP connection")
        return 1
    print(f"HTTP connection: {http_id}")

    # ---- custom variables: the buttons are useless without them --------------------
    cv = cfg.setdefault("custom_variables", {})
    order = max((v.get("sortOrder", 0) for v in cv.values()), default=0)
    added = []
    for label, i in CAMS:
        for suffix, desc in (("mode", f"{label} framing profile"),
                             ("shot", f"{label} current stored shot"),
                             ("shotnum", f"{label} current shot number")):
            name = f"cam{i}_{suffix}"
            if name not in cv:
                order += 1
                cv[name] = {"description": desc, "defaultValue": "",
                            "persistCurrentValue": False, "sortOrder": order}
                added.append(name)
    if "framing" not in cv:
        order += 1
        cv["framing"] = {"description": "Learned framing rule", "defaultValue": "",
                         "persistCurrentValue": False, "sortOrder": order}
        added.append("framing")
    print(f"custom variables added: {len(added)}")

    # ---- page 12: the per-camera MODE row, plus the global column -------------------
    p12 = cfg["pages"][PTZ_PAGE]
    p12["name"] = p12.get("name") or "PTZ Tracking"
    grid = p12["controls"]
    r3 = grid.setdefault("3", {})

    for col, (label, i) in enumerate(CAMS, start=1):
        r3[str(col)] = button(
            f"{label}\\n$(internal:custom_cam{i}_mode)", http_id, [f"{SERVER}/mode/{i}"],
            [when(f"cam{i}_mode", m, c) for m, c in MODE_COLORS.items()])
    r3["0"] = button("MODE\\nALL", http_id, [f"{SERVER}/mode/all"])

    grid["0"]["6"] = button("TRACK\\nALL", http_id, [f"{SERVER}/start"], bg=GREEN)
    grid["1"]["6"] = button("STOP\\nALL", http_id, [f"{SERVER}/stop"], bg=RED)
    grid["2"]["6"] = button("AUTO\\nALL", http_id, [f"{SERVER}/auto"])
    grid["0"]["7"] = button("LEARN\\nFRAMING", http_id, [f"{SERVER}/learnframing"], bg=0x2C3E50)
    # Hand every camera to the RP150 at once, with no homing move. The panic button.
    grid["1"]["7"] = button("CLAIM\\nALL", http_id, [f"{SERVER}/take"], bg=AMBER)
    grid["2"]["7"] = {"type": "pageup"}          # -> page 13, the shots

    # ---- page 13: one column per camera; recall on top, store beneath ---------------
    shots = {"0": {}, "1": {}, "2": {}, "3": {}}
    for col, (label, i) in enumerate(CAMS):
        shots["0"][str(col)] = button(
            f"{label}\\nSHOT\\n$(internal:custom_cam{i}_shot)", http_id,
            [f"{SERVER}/shot/{i}"],
            [when(f"cam{i}_shot", n, c) for n, c in
             (("WIDE", 0x1F3A93), ("MED", 0x145A32), ("TIGHT", 0x6C3483))])
        for slot in (1, 2, 3):
            shots[str(slot)][str(col)] = button(
                f"SET {label}\\n{['WIDE', 'MED', 'TIGHT'][slot - 1]}", http_id,
                [f"{SERVER}/setshot/{i}/{slot}"], bg=0x3A3A3A)
    shots["3"]["7"] = {"type": "pagedown"}       # <- back to page 12

    cfg["pages"][SHOT_PAGE] = {
        "name": "PTZ Shots",
        "controls": shots,
        "gridSize": p12.get("gridSize", {"minColumn": 0, "maxColumn": 7,
                                         "minRow": 0, "maxRow": 3}),
    }

    with open(OUT, "w") as f:
        json.dump(cfg, f)
    n12 = sum(len(r) for r in grid.values())
    n13 = sum(len(r) for r in shots.values())
    print(f"\nwrote {OUT}")
    print(f"  page {PTZ_PAGE}: {n12} buttons   page {SHOT_PAGE}: {n13} buttons")
    print(f"  variables: {', '.join(added) if added else 'none needed'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
