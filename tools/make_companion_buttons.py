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

import copy
import gzip
import io
import json
import sys
import urllib.request

COMPANION = "http://localhost:8000"
SERVER = "http://localhost:8765"
OUT = "ptz_buttons.companionconfig"

# Cameras, in the order they sit on the deck. The labels are the operator's, not the IPs —
# the numbering follows the physical layout in the room. Getting this wrong puts the right
# button on the wrong camera, so it must stay in step with HOSTS in companion_server.py.
CAMS = [("Cam 1", "14"), ("Cam 2", "22"), ("Cam 3", "12"), ("Cam 4", "13"),
        ("Cam 5", "11"), ("Cam 6", "15"), ("Cam 7", "16"), ("Cam 8", "10")]

PTZ_PAGE = "12"
SHOT_PAGE = "13"
# Seven cameras need all of columns 1-7 on the tracking page, which leaves nowhere for the
# ALL/global buttons that used to sit in columns 6-7. They get their own page rather than
# being dropped — losing STOP ALL before a show is not an acceptable trade.
GLOBAL_PAGE = "14"

# Button colour per reported camera state, so the deck reads at a glance under show lighting.
STATE_COLORS = {
    "tracking": 0x00A651,   # green  - following someone
    "locked":   0x6C3483,   # purple - following a specific person the operator picked
    "waiting":  0x145A32,   # dark green - armed, searching for a subject
    "homing":   0xB9770E,   # amber  - returning to its home shot
    "manual":   0x1F3A93,   # blue   - handed to the RP150
    "offline":  0xCC2200,   # red    - not reachable
}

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
    # Keep the untouched original so we can prove, before he imports it, that we changed
    # ONLY our own pages. A full import replaces the whole config, so a page quietly lost
    # here is a page lost on the show floor.
    original = copy.deepcopy(cfg)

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
        # The BARE cam<octet> holds the tracking state and is what colours the TRACK
        # button. It is easy to forget because the older cameras already had one — but a
        # newly added camera does not, and its button then never changes colour.
        for name, desc in ((f"cam{i}", f"{label} tracking state"),
                           (f"cam{i}_mode", f"{label} framing profile"),
                           (f"cam{i}_shot", f"{label} current stored shot"),
                           (f"cam{i}_shotnum", f"{label} current shot number")):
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

    # ---- safety: never clobber a page that holds someone else's show ----------------
    # This is a live 200+ button config. Pages 12 and 13 are ours by prior agreement, but
    # GLOBAL_PAGE is new — if it already holds buttons, stop rather than silently
    # overwrite an event page.
    existing = cfg["pages"].get(GLOBAL_PAGE)
    if existing and sum(len(r) for r in (existing.get("controls") or {}).values()):
        print(f"page {GLOBAL_PAGE} already has buttons "
              f"(name={existing.get('name')!r}) — refusing to overwrite it.")
        return 1

    p12 = cfg["pages"][PTZ_PAGE]
    grid_size = p12.get("gridSize", {"minColumn": 0, "maxColumn": 7,
                                     "minRow": 0, "maxRow": 3})

    # The tracking page puts one camera per column starting at column 1, because column 0
    # carries page navigation. On an 8-wide XL that tops out at SEVEN cameras. An eighth
    # would be written to column 8, which does not exist — Companion would silently drop
    # it and the deck would come up a camera short with no error. Fail here instead.
    max_cams = grid_size["maxColumn"] - grid_size["minColumn"]      # one column reserved
    if len(CAMS) > max_cams:
        print(f"{len(CAMS)} cameras will not fit: the tracking page has "
              f"{max_cams} usable columns (column {grid_size['minColumn']} is page nav).\n"
              f"Split them across two tracking pages, or drop a per-camera row to free "
              f"column {grid_size['minColumn']} — this needs a layout decision, not a guess.")
        return 1

    # ---- page 12: one column per camera, four per-camera actions down the rows -------
    # Seven cameras fill columns 1-7, so column 0 is the only space left and it carries
    # page navigation. The ALL buttons that used to live in columns 6-7 move to their own
    # page (below) — they are not dropped.
    p12["name"] = "PTZ Tracking"
    grid = {"0": {}, "1": {}, "2": {}, "3": {}}
    for col, (label, i) in enumerate(CAMS, start=1):
        grid["0"][str(col)] = button(
            f"{label}\\nTRACK", http_id, [f"{SERVER}/toggle/{i}"],
            [when(f"cam{i}", st, c) for st, c in STATE_COLORS.items()])
        grid["1"][str(col)] = button(
            f"{label}\\nSET HOME", http_id, [f"{SERVER}/sethome/{i}"], bg=0x3A3A3A)
        grid["2"][str(col)] = button(
            f"{label}\\nCLAIM", http_id, [f"{SERVER}/take/{i}"], bg=AMBER)
        grid["3"][str(col)] = button(
            f"{label}\\n$(internal:custom_cam{i}_mode)", http_id, [f"{SERVER}/mode/{i}"],
            [when(f"cam{i}_mode", m, c) for m, c in MODE_COLORS.items()])
    grid["0"]["0"] = {"type": "pageup"}          # -> page 13, the shots
    grid["3"]["0"] = {"type": "pagedown"}        # <- page 11
    p12["controls"] = grid
    p12["gridSize"] = grid_size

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
    shots["0"]["7"] = {"type": "pageup"}         # -> page 14, the ALL buttons
    shots["3"]["7"] = {"type": "pagedown"}       # <- back to page 12

    cfg["pages"][SHOT_PAGE] = {
        "name": "PTZ Shots", "controls": shots, "gridSize": grid_size,
    }

    # ---- page 14: the ALL buttons, evicted from page 12 by the seventh camera --------
    glob = {"0": {}, "1": {}, "2": {}, "3": {}}
    glob["0"]["0"] = button("TRACK\\nALL", http_id, [f"{SERVER}/start"], bg=GREEN)
    glob["0"]["1"] = button("STOP\\nALL", http_id, [f"{SERVER}/stop"], bg=RED)
    glob["0"]["2"] = button("AUTO\\nALL", http_id, [f"{SERVER}/auto"])
    # Hand every camera to the RP150 at once, with no homing move. The panic button.
    glob["0"]["3"] = button("CLAIM\\nALL", http_id, [f"{SERVER}/take"], bg=AMBER)
    glob["1"]["0"] = button("MODE\\nALL", http_id, [f"{SERVER}/mode/all"])
    # Learn Framing reads whatever the camera is SHOWING, so a tracking camera teaches it
    # its own output and the framing ratchets looser every press. Keep it away from the
    # per-camera page so it cannot be hit by accident mid-show: TAKE the camera first.
    glob["1"]["1"] = button("LEARN\\nFRAMING", http_id, [f"{SERVER}/learnframing"],
                            bg=0x2C3E50)
    glob["3"]["7"] = {"type": "pagedown"}        # <- back to page 13

    cfg["pages"][GLOBAL_PAGE] = {
        "name": "PTZ Global", "controls": glob, "gridSize": grid_size,
    }

    # ---- verify we touched nothing but our own pages --------------------------------
    ours = {PTZ_PAGE, SHOT_PAGE, GLOBAL_PAGE}
    damaged = []
    for pg, before in original["pages"].items():
        if pg in ours:
            continue
        after = cfg["pages"].get(pg)
        if after != before:
            damaged.append(pg)
    if damaged:
        print(f"REFUSING TO WRITE — pages {damaged} changed but are not ours")
        return 1
    lost = [v for v in original.get("custom_variables", {}) if v not in cv]
    if lost:
        print(f"REFUSING TO WRITE — custom variables would be lost: {lost}")
        return 1

    with open(OUT, "w") as f:
        json.dump(cfg, f)
    counts = {PTZ_PAGE: grid, SHOT_PAGE: shots, GLOBAL_PAGE: glob}
    print(f"\nwrote {OUT}")
    for pg, g in counts.items():
        print(f"  page {pg} ({cfg['pages'][pg]['name']}): "
              f"{sum(len(r) for r in g.values())} buttons")
    print(f"  cameras: {', '.join(f'{lbl}=.{i}' for lbl, i in CAMS)}")
    print(f"  variables added: {', '.join(added) if added else 'none needed'}")
    print(f"  other pages verified unchanged: {len(original['pages']) - len(ours & set(original['pages']))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
