# Geometry and colors for the DeiceBUF visualizer.
#
# A SCHEMATIC of BUF, not a map. What is real: the gates' order and spacing
# (same positions the travel matrix uses), every TIME (taxi, travel, spray, holdover), which comes
# from the trace. Taxi routes, the pad and the runway are drawn where they read well.
#
# World units: x in [0, 100], y in [0, 72], y up. Walk order around the terminal is
# gates 1 -> 26 along the south face, then 25 -> 9 back along the north face.

from dataclasses import dataclass
from functools import lru_cache
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "data" / "travel_time"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import constants as C

W, H = 100.0, 72.0

# Terminal
X0 = 10.0                      # x of gate 1
SIDE_A_SPAN = 76.0             # world units for the south face (gates 1..26)
A_Y, B_Y = 40.5, 53.2          # aircraft centers, south and north faces
BLD_A = (6.5, 43.4, 90.0, 47.6)          # x0, y0, x1, y1: main bar
BLD_B = (48.5, 47.6, 86.5, 50.9)         # pier the north gates hang off
ROAD_A_Y, ROAD_B_Y, ROAD_EAST_X = 35.6, 57.6, 92.4   # crew service road (walk order)

# Airside
T_Y = 29.0                     # main taxiway (south of the apron)
N_Y = 62.4                     # north taxi lane behind the pier
EAST_X = 96.8                  # east connector, north lane -> main taxiway
HOLD = (3.6, 11.6)             # runway hold-short point
RWY_Y, RWY_X0, RWY_X1, RWY_W = 5.4, 3.6, 97.5, 3.6
QUEUE_GAP = 4.3                # spacing of aircraft waiting at the hold line

# Pad (pad mode only)
PAD_BOX = (14.0, 15.2, 40.0, 23.0)
PAD_BAY_Y = 19.1
PAD_STUB_X0, PAD_STUB_DX = 46.5, 5.0     # holding line for aircraft waiting at the pad
PAD_EXIT_Y = HOLD[1]
FLUID_STORE = (9.6, 19.1)                # where pad crews refill

PLANE_LEN = {C.SIZE_REGIONAL: 3.0, C.SIZE_NARROWBODY: 4.0}   # nose-to-tail, world units

# ---------------------------------------------------------------------------------------
# Themes. Fluid colours follow the real ones: Type I is dyed orange, Type IV green.

THEMES = {
    "dark": dict(
        bg="#0a101c", panel="#0f1828", panel_edge="#1f2b42",
        grass="#0f1a26", apron="#18233a", apron_edge="#22304b",
        taxi="#273350", taxi_line="#c9a227", runway="#2b3245", runway_mark="#e8edf5",
        building="#2a3854", building_edge="#4a5d84", building_text="#9fb0cf",
        text="#e8eef8", muted="#8796b3", faint="#4b5a78", grid="#1b2740",
        boarding="#55657f", waiting="#d6e2f3", waiting_edge="#8fbaff", service="#ffffff",
        type_i="#f5a524", type_iv="#36c98a", returning="#ff5d5d", cancelled="#ff5d5d",
        plane_edge="#0a101c", late="#ff7b72",
        ring_ok="#36c98a", ring_warn="#f5a524", ring_bad="#ff5d5d",
        crews=["#4cc9f0", "#f15bb5", "#c3f584", "#ffd166"], crew_oos="#6b7280",
        snow="#ffffff", depot="#3a4a6b",
        wx=["#1b2740", "#3d5a8a", "#5f86c4", "#8db4f0", "#d8e7ff"],
        closed="#ff5d5d", pad="#1f3b37", pad_edge="#36c98a", stub="#1d2a40",
    ),
    "light": dict(
        bg="#f4f6fa", panel="#ffffff", panel_edge="#d5dbe6",
        grass="#e3eadf", apron="#d9dee7", apron_edge="#c4cbd8",
        taxi="#b9c1cf", taxi_line="#c99a12", runway="#5b6274", runway_mark="#ffffff",
        building="#7b8aa6", building_edge="#5d6c88", building_text="#eef2f8",
        text="#141b2b", muted="#5a6781", faint="#9aa6bb", grid="#e4e8ef",
        boarding="#9aa6bb", waiting="#ffffff", waiting_edge="#2f6fd6", service="#ffffff",
        type_i="#e08a00", type_iv="#16a36b", returning="#d93636", cancelled="#d93636",
        plane_edge="#2b3245", late="#d93636",
        ring_ok="#16a36b", ring_warn="#e08a00", ring_bad="#d93636",
        crews=["#0a8fc7", "#c2187a", "#5f9e12", "#c98b00"], crew_oos="#8a8f99",
        snow="#9fb2d6", depot="#8a97b0",
        wx=["#e9edf4", "#c6d6f2", "#9dbbec", "#6f99de", "#3a6fc4"],
        closed="#d93636", pad="#d5efe4", pad_edge="#16a36b", stub="#cfd6e2",
    ),
}

FONT_HEAD = ["Bahnschrift", "DejaVu Sans"]          # DIN-like, airport signage feel
FONT_BODY = ["Segoe UI", "DejaVu Sans"]
FONT_MONO = ["Cascadia Mono", "Consolas", "DejaVu Sans Mono"]

# Polylines with arclength lookup and heading
class Poly:
    # Pts: (n, 2). rev[i] marks segment i as driven backwards (a pushback), so the
    # nose points against the direction of motion there.
    def __init__(self, pts, rev=None):
        self.pts = np.asarray(pts, dtype=float)
        d = np.diff(self.pts, axis=0)
        self.seg_len = np.hypot(d[:, 0], d[:, 1])
        self.cum = np.concatenate([[0.0], np.cumsum(self.seg_len)])
        self.length = float(self.cum[-1])
        self.rev = list(rev) if rev is not None else [False] * len(d)
        self._dir = np.degrees(np.arctan2(d[:, 1], d[:, 0])) if len(d) else np.zeros(0)

    def _seg(self, s):
        s = min(max(s, 0.0), self.length)
        i = int(np.searchsorted(self.cum, s, side="right") - 1)
        return min(max(i, 0), len(self.seg_len) - 1), s

    def point(self, s):
        if len(self.seg_len) == 0:
            return tuple(self.pts[0])
        i, s = self._seg(s)
        u = (s - self.cum[i]) / self.seg_len[i] if self.seg_len[i] > 0 else 0.0
        p = self.pts[i] + u * (self.pts[i + 1] - self.pts[i])
        return float(p[0]), float(p[1])

    def _heading_seg(self, i):
        h = self._dir[i]
        return h + 180.0 if self.rev[i] else h

    # Nose direction at arclength s, smoothed over +-w so corners turn instead of snapping.
    def heading(self, s, w=1.1):
        if len(self.seg_len) == 0:
            return 0.0
        vx = vy = 0.0
        for ds in (-w, -w / 2, 0.0, w / 2, w):
            i, _ = self._seg(s + ds)
            h = math.radians(self._heading_seg(i))
            vx += math.cos(h)
            vy += math.sin(h)
        return math.degrees(math.atan2(vy, vx))

    def reversed(self):
        # Driving the same route the other way, nose first all the way (taxi-in).
        return Poly(self.pts[::-1], rev=[False] * len(self.seg_len))

    def __add__(self, other):
        a = self.pts if len(self.pts) else np.zeros((0, 2))
        b = other.pts
        join = len(a) and np.allclose(a[-1], b[0])
        pts = np.vstack([a, b[1:] if join else b])
        rev = self.rev + ([] if join else [False]) + other.rev
        return Poly(pts, rev=rev)



# Gates
@lru_cache(maxsize=1)
def gate_walk_positions() -> list[float]:
    import travel_time
    _, pos = travel_time.load_distance()     # internal gate order, feet along the walk
    return [float(p) for p in pos]


@lru_cache(maxsize=1)
def _walk_turn() -> float:
    # Walk position of the far end of the south face (gate 26).
    return gate_walk_positions()[C.GATE_INDEX["26"]]


def _scale() -> float:
    return SIDE_A_SPAN / _walk_turn()


def gate_side(g: int) -> str:
    return "A" if gate_walk_positions()[g] <= _walk_turn() + 1e-6 else "B"


def gate_xy(g: int) -> tuple[float, float]:
    p, turn = gate_walk_positions()[g], _walk_turn()
    if p <= turn + 1e-6:
        return X0 + p * _scale(), A_Y
    return X0 + (2 * turn - p) * _scale(), B_Y


def gate_heading(g: int) -> float:
    return 90.0 if gate_side(g) == "A" else -90.0      # nose to the building


# Crew service road, following the walk: south road west->east, round the east end,
# north road east->west. Arclength along it is monotone in walk position.
@lru_cache(maxsize=1)
def service_road() -> Poly:
    xb_min = gate_xy(C.GATE_INDEX["9"])[0] - 3.0
    return Poly([(X0 - 3.0, ROAD_A_Y), (ROAD_EAST_X, ROAD_A_Y),
                 (ROAD_EAST_X, ROAD_B_Y), (xb_min, ROAD_B_Y)])


def road_s(g: int) -> float:
    x, _ = gate_xy(g)
    if gate_side(g) == "A":
        return x - (X0 - 3.0)
    return (ROAD_EAST_X - (X0 - 3.0)) + (ROAD_B_Y - ROAD_A_Y) + (ROAD_EAST_X - x)


def truck_at_gate(g: int, offset: float = 0.0) -> tuple[float, float]:
    x, _ = gate_xy(g)
    return (x + offset, ROAD_A_Y if gate_side(g) == "A" else ROAD_B_Y)


def depot_xy() -> tuple[float, float]:
    return truck_at_gate(C.DEPOT_GATE)


# Airside routes

@lru_cache(maxsize=1)
def queue_line() -> Poly:
    # From the hold line north up the connector, then east along the main taxiway.
    return Poly([HOLD, (HOLD[0], T_Y), (EAST_X, T_Y)])


def queue_point(slot: int):
    q = queue_line()
    s = slot * QUEUE_GAP
    x, y = q.point(s)
    return x, y, q.heading(s, w=0.3) + 180.0        # facing the hold line


# Gate -> main taxiway: pushback (tail first, swinging the nose toward the taxi
# direction), then forward. Ends on the main taxiway heading west.
@lru_cache(maxsize=None)
def pushback(g: int) -> Poly:
    x, y = gate_xy(g)
    if gate_side(g) == "A":
        back = Poly([(x, y), (x, y - 5.6), (x + 0.6, y - 8.6), (x + 2.6, T_Y + 0.0)],
                    rev=[True, True, True])
        return back
    # North face: push north, nose swings east, then the north lane east and down.
    back = Poly([(x, y), (x, y + 5.6), (x - 0.6, y + 8.3), (x - 2.6, N_Y)], rev=[True, True, True])
    return back + Poly([(x - 2.6, N_Y), (EAST_X, N_Y), (EAST_X, T_Y)])


def _taxiway_west(from_x: float, to_x: float) -> Poly:
    return Poly([(from_x, T_Y), (to_x, T_Y)])


# Full outbound route to queue position `slot` at the hold line (gate mode, and clean
# aircraft in pad mode).
@lru_cache(maxsize=None)
def outbound(g: int, slot: int = 0) -> Poly:
    p = pushback(g)
    end_x, _ = p.point(p.length)
    qs = slot * QUEUE_GAP
    q = queue_line()
    leg_up = T_Y - HOLD[1]
    if qs <= leg_up:
        tail = Poly([(end_x, T_Y), (HOLD[0], T_Y), q.point(qs)])
    else:
        x_q = HOLD[0] + (qs - leg_up)
        tail = Poly([(end_x, T_Y), (max(x_q, HOLD[0]), T_Y)])
    return p + tail


# Pad geometry
def pad_bay(k: int, n_crews: int) -> tuple[float, float]:
    x0, _, x1, _ = PAD_BOX
    inner0, inner1 = x0 + 5.5, x1 - 1.5
    return inner0 + (k + 0.5) * (inner1 - inner0) / max(1, n_crews), PAD_BAY_Y


def pad_stub(slot: int) -> tuple[float, float]:
    return PAD_STUB_X0 + slot * PAD_STUB_DX, PAD_BAY_Y


@lru_cache(maxsize=None)
def to_pad(g: int, slot: int) -> Poly:
    p = pushback(g)
    end_x, _ = p.point(p.length)
    sx, sy = pad_stub(slot)
    return p + Poly([(end_x, T_Y), (sx + 2.2, T_Y), (sx + 0.6, sy + 2.2), (sx, sy)])


@lru_cache(maxsize=None)
def pad_to_hold(k: int, n_crews: int) -> Poly:
    bx, by = pad_bay(k, n_crews)
    return Poly([(bx, by), (bx - 3.2, by), (bx - 4.6, PAD_EXIT_Y + 1.6),
                 (bx - 6.8, PAD_EXIT_Y), HOLD])


@lru_cache(maxsize=1)
def hold_to_pad_stub() -> Poly:
    sx, sy = pad_stub(0)
    return Poly([HOLD, (sx - 2.0, PAD_EXIT_Y), (sx, sy - 2.0), (sx, sy)])


@lru_cache(maxsize=1)
def takeoff_path() -> Poly:
    return Poly([HOLD, (HOLD[0], RWY_Y), (RWY_X1, RWY_Y)])


def pad_idle_spot(k: int) -> tuple[float, float]:
    x0, y0, _, y1 = PAD_BOX
    return x0 + 2.4, y1 - 2.0 - k * 2.4


@dataclass(frozen=True)
class Anchor:
    x: float
    y: float
    heading: float
    alpha: float = 1.0
    scale: float = 1.0


def lerp_angle(a: float, b: float, u: float) -> float:
    d = (b - a + 180.0) % 360.0 - 180.0
    return a + d * u


def lerp_anchor(a: Anchor, b: Anchor, u: float) -> Anchor:
    if a.alpha <= 0.0 and b.alpha > 0.0:       # appearing: no slide from nowhere
        return Anchor(b.x, b.y, b.heading, b.alpha * u, b.scale)
    if b.alpha <= 0.0 and a.alpha > 0.0:       # disappearing
        return Anchor(a.x, a.y, a.heading, a.alpha * (1 - u), a.scale)
    return Anchor(a.x + (b.x - a.x) * u, a.y + (b.y - a.y) * u,
                  lerp_angle(a.heading, b.heading, u),
                  a.alpha + (b.alpha - a.alpha) * u, a.scale + (b.scale - a.scale) * u)


# Glyphs: unit shapes pointing +x, scaled and rotated at draw time.

def plane_outline() -> np.ndarray:
    half = [(0.50, 0.00), (0.46, 0.035), (0.38, 0.055), (0.10, 0.06), (-0.06, 0.50),
            (-0.15, 0.50), (-0.10, 0.06), (-0.36, 0.05), (-0.45, 0.19), (-0.51, 0.19),
            (-0.48, 0.03), (-0.50, 0.00)]
    other = [(x, -y) for x, y in reversed(half[1:-1])]
    return np.array(half + other + [half[0]])


def truck_outline() -> np.ndarray:
    # Top view: cab at +x, a boom stub on the bed.
    return np.array([(0.5, 0.22), (0.5, -0.22), (0.22, -0.26), (-0.5, -0.26), (-0.5, 0.26),
                     (0.22, 0.26), (0.5, 0.22)])


def wheels_up_label(minutes_after_midnight: float) -> str:
    m = int(round(minutes_after_midnight)) % C.MINUTES_PER_DAY
    return f"{m // 60:02d}:{m % 60:02d}"