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
# Eight cameras use every column of the live page, so the per-camera MODE row and the
# third stored shot moved here rather than being dropped. Both are setup actions; the
# live page keeps only what gets pressed mid-show.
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
    # A page we generated on a previous run is ours to rewrite — it will be full of
    # buttons and that is expected. Anything else with buttons on it is an event page,
    # and losing one to a regeneration is not recoverable from here.
    existing = cfg["pages"].get(GLOBAL_PAGE)
    if existing and sum(len(r) for r in (existing.get("controls") or {}).values()):
        name = existing.get("name") or ""
        if not name.startswith("PTZ "):
            print(f"page {GLOBAL_PAGE} already has buttons and is not ours "
                  f"(name={name!r}) — refusing to overwrite it.")
            return 1
        print(f"page {GLOBAL_PAGE} ({name!r}) is a previous PTZ page — rewriting it")

    p12 = cfg["pages"][PTZ_PAGE]
    grid_size = p12.get("gridSize", {"minColumn": 0, "maxColumn": 7,
                                     "minRow": 0, "maxRow": 3})

    # One camera per COLUMN across the full width. At eight cameras that consumes every
    # column, which is why the per-camera MODE row moved off the live page — see below.
    # Beyond that the grid simply has no room, and Companion silently drops an off-grid
    # button rather than erroring, so refuse here instead of shipping a short deck.
    cols = grid_size["maxColumn"] - grid_size["minColumn"] + 1
    if len(CAMS) > cols:
        print(f"{len(CAMS)} cameras will not fit: the grid is {cols} columns wide and the "
              f"layout is one camera per column. This needs a layout decision, not a guess.")
        return 1

    # ---- page 12 (LIVE): every camera reachable without a page flip ----------------
    # Eight cameras use all eight columns, so the per-camera MODE button had to leave this
    # page. It went to page 14 rather than being dropped: changing a framing profile is a
    # setup action, while TRACK / SET HOME / CLAIM are things you hit mid-show. The bottom
    # row is the ALL buttons, which used to live in columns 6-7 before the rig grew.
    p12["name"] = "PTZ Track"
    grid = {"0": {}, "1": {}, "2": {}, "3": {}}
    for col, (label, i) in enumerate(CAMS):
        grid["0"][str(col)] = button(
            f"{label}\\nTRACK", http_id, [f"{SERVER}/toggle/{i}"],
            [when(f"cam{i}", st, c) for st, c in STATE_COLORS.items()])
        grid["1"][str(col)] = button(
            f"{label}\\nSET HOME", http_id, [f"{SERVER}/sethome/{i}"], bg=0x3A3A3A)
        grid["2"][str(col)] = button(
            f"{label}\\nCLAIM", http_id, [f"{SERVER}/take/{i}"], bg=AMBER)
    grid["3"]["0"] = button("TRACK\\nALL", http_id, [f"{SERVER}/start"], bg=GREEN)
    grid["3"]["1"] = button("STOP\\nALL", http_id, [f"{SERVER}/stop"], bg=RED)
    grid["3"]["2"] = button("AUTO\\nALL", http_id, [f"{SERVER}/auto"])
    # Hand every camera to the RP150 at once, with no homing move. The panic button.
    grid["3"]["3"] = button("CLAIM\\nALL", http_id, [f"{SERVER}/take"], bg=AMBER)
    grid["3"]["4"] = button("MODE\\nALL", http_id, [f"{SERVER}/mode/all"])
    # Learn Framing reads whatever the camera is SHOWING, so a TRACKING camera teaches it
    # its own output and the framing ratchets looser on every press. It stays on the live
    # page because it is used between speakers, but TAKE the camera before pressing it.
    grid["3"]["5"] = button("LEARN\\nFRAMING", http_id, [f"{SERVER}/learnframing"],
                            bg=0x2C3E50)
    grid["3"]["7"] = {"type": "pageup"}          # -> page 13
    p12["controls"] = grid
    p12["gridSize"] = grid_size

    # ---- page 13: recall a stored shot, and store WIDE/MED ---------------------------
    shots = {"0": {}, "1": {}, "2": {}, "3": {}}
    for col, (label, i) in enumerate(CAMS):
        shots["0"][str(col)] = button(
            f"{label}\\nSHOT\\n$(internal:custom_cam{i}_shot)", http_id,
            [f"{SERVER}/shot/{i}"],
            [when(f"cam{i}_shot", n, c) for n, c in
             (("WIDE", 0x1F3A93), ("MED", 0x145A32), ("TIGHT", 0x6C3483))])
        shots["1"][str(col)] = button(f"SET {label}\\nWIDE", http_id,
                                      [f"{SERVER}/setshot/{i}/1"], bg=0x3A3A3A)
        shots["2"][str(col)] = button(f"SET {label}\\nMED", http_id,
                                      [f"{SERVER}/setshot/{i}/2"], bg=0x3A3A3A)
    shots["3"]["0"] = {"type": "pagedown"}       # <- page 12
    shots["3"]["7"] = {"type": "pageup"}         # -> page 14
    cfg["pages"][SHOT_PAGE] = {
        "name": "PTZ Shots", "controls": shots, "gridSize": grid_size,
    }

    # ---- page 14: the per-camera MODE row, plus the third stored shot ----------------
    extra = {"0": {}, "1": {}, "2": {}, "3": {}}
    for col, (label, i) in enumerate(CAMS):
        extra["0"][str(col)] = button(
            f"{label}\\n$(internal:custom_cam{i}_mode)", http_id, [f"{SERVER}/mode/{i}"],
            [when(f"cam{i}_mode", m, c) for m, c in MODE_COLORS.items()])
        extra["1"][str(col)] = button(f"SET {label}\\nTIGHT", http_id,
                                      [f"{SERVER}/setshot/{i}/3"], bg=0x3A3A3A)
    extra["3"]["0"] = {"type": "pagedown"}       # <- page 13
    cfg["pages"][GLOBAL_PAGE] = {
        "name": "PTZ Modes", "controls": extra, "gridSize": grid_size,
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
    counts = {PTZ_PAGE: grid, SHOT_PAGE: shots, GLOBAL_PAGE: extra}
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
