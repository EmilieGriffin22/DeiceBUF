# Draws DeiceBUF episode traces with matplotlib.
#
# Renderer(trace).draw(fig, tau) draws the episode at continuous time tau (ticks).
# Between ticks, positions are interpolated: taxiing aircraft and driving trucks
# move with their real timers (released_at -> pushed_until, travel start -> busy_until),
# everything else eases from its spot at tick floor(tau) to its spot at the next tick.
#
# CLI (still frames):
#   python visualizer/render.py results/viz/traces/storms_gate_FCFSPolicy_ep1378.pkl.gz --tick 90 180
#   python visualizer/render.py TRACE --tick 120 --theme light --out results/viz/stills

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle, FancyBboxPatch, Wedge, Circle

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "envs", Path(__file__).resolve().parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import constants as C
from state import JobStatus as S, CrewPhase as P
import scene as G
from scene import Anchor
from episode_trace import EpisodeTrace, NONE

FIG_W, FIG_H, DPI = 19.2, 10.8, 100       # 1920 x 1080
TAKEOFF_TICKS = 3.4                         # how long the takeoff roll is shown (minutes)
SNOW_PER_INTENSITY = [0, 70, 160, 300, 520]
INTENSITY_LABEL = ["No snow", "Very light snow", "Light snow", "Moderate snow", "Heavy snow"]
PHASE_LABEL = {P.IDLE: "Idle", P.TRAVELING: "Driving", P.SPRAYING: "Spraying",
               P.REFILLING: "Refilling", P.OUT_OF_SERVICE: "Broken down"}

AT_GATE_GATE_MODE = (S.BOARDING, S.AWAITING_DEICE, S.IN_SERVICE, S.TREATED)
AT_GATE_PAD_MODE = (S.BOARDING, S.READY_AT_GATE)
APPEAR_BEFORE_DEP = 55        # a boarding aircraft is drawn from sched_dep - 55 min


def _ease(u: float) -> float:
    u = min(max(u, 0.0), 1.0)
    return u * u * (3 - 2 * u)


PUSHBACK_SLOWDOWN = 3.0     # a tug-pushed segment takes this many times longer per unit length


# Arclength reached at time fraction u of a taxi leg. The leg's total time is the
# model's; this only shares it out so the pushback is slower than the taxi.
def _slow_pushback(path, u: float) -> float:
    w = np.array([PUSHBACK_SLOWDOWN if r else 1.0 for r in path.rev])
    eff = np.concatenate([[0.0], np.cumsum(path.seg_len * w)])
    target = u * eff[-1]
    i = int(min(np.searchsorted(eff, target, side="right") - 1, len(w) - 1))
    return float(path.cum[i] + (target - eff[i]) / w[i])


def _rot(pts: np.ndarray, deg: float) -> np.ndarray:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return pts @ np.array([[c, s], [-s, c]])


class Renderer:
    def __init__(self, tr: EpisodeTrace, theme: str = "dark"):
        self.tr = tr
        self.c = G.THEMES[theme]
        self.text_scale = 1.0     # < 1 when the scene is drawn smaller (side-by-side)
        self.line_scale = 1.0
        self.theme = theme
        m = tr.meta
        self.pad = m["deice_mode"] == "pad"
        self.n_crews = m["n_crews"]
        self.jobs = m["jobs"]
        self.F = tr.n_frames
        self.st = tr.jobs_int["status"]
        self._precompute()
        self._snow = np.random.default_rng(7).random((max(SNOW_PER_INTENSITY), 4))

    def _fs(self, v: float) -> float:
        return v * self.text_scale

    # Precomputation over the whole trace

    def _precompute(self):
        tr, F, J = self.tr, self.F, len(self.jobs)
        st = self.st
        self.run_start = np.zeros((F, J), dtype=np.int32)
        self.run_prev = np.full((F, J), NONE, dtype=np.int32)
        for f in range(1, F):
            same = st[f] == st[f - 1]
            self.run_start[f] = np.where(same, self.run_start[f - 1], f)
            self.run_prev[f] = np.where(same, self.run_prev[f - 1], st[f - 1])

        # Last crew to work each job (pad bay), carried forward.
        serving = tr.crews_int["serving"]
        self.last_crew = np.full((F, J), NONE, dtype=np.int32)
        for f in range(F):
            if f:
                self.last_crew[f] = self.last_crew[f - 1]
            for c in range(self.n_crews):
                if serving[f, c] != NONE:
                    self.last_crew[f, serving[f, c]] = c

        # Which aircraft is drawn at each gate: the earliest scheduled one there.
        at_gate = AT_GATE_PAD_MODE if self.pad else AT_GATE_GATE_MODE
        self.gate_show = np.zeros((F, J), dtype=bool)
        sched = np.array([j["sched_dep"] for j in self.jobs])
        gates = np.array([j["gate"] for j in self.jobs])
        order = np.lexsort((np.arange(J), sched))
        # Ready (or cancelled) aircraft hidden behind the one drawn at their gate: shown
        # as a "+N" badge so no flight is ever invisible. {frame: {gate: n}}
        self.gate_extra = [dict() for _ in range(F)]
        for f in range(F):
            taken = set()
            for j in order:
                stuck = st[f, j] == S.CANCELLED and f > 0 and st[f - 1, j] in at_gate
                if st[f, j] in at_gate or stuck:
                    if gates[j] not in taken:
                        taken.add(gates[j])
                        if st[f, j] != S.BOARDING or f >= sched[j] - APPEAR_BEFORE_DEP:
                            self.gate_show[f, j] = True
                    elif st[f, j] != S.BOARDING:
                        self.gate_extra[f][gates[j]] = self.gate_extra[f].get(gates[j], 0) + 1

        # Pad holding line: rank among aircraft waiting at the pad.
        # Aircraft taxiing to the pad head for the spot behind those already waiting,
        # in arrival order.
        self.stub_slot = np.zeros((F, J), dtype=np.int32)
        self.to_pad_slot = np.zeros((F, J), dtype=np.int32)
        if self.pad:
            pushed_until = tr.jobs_int["pushed_until"]
            for f in range(F):
                waiting = [j for j in order if st[f, j] == S.AWAITING_DEICE]
                for k, j in enumerate(waiting):
                    self.stub_slot[f, j] = k
                inbound = sorted((j for j in range(J) if st[f, j] == S.TO_PAD), key=lambda j: (pushed_until[f, j], j))
                for k, j in enumerate(inbound):
                    self.to_pad_slot[f, j] = len(waiting) + k

        # Crew phase runs.
        ph = tr.crews_int["phase"]
        self.crew_run_start = np.zeros_like(ph)
        for f in range(1, F):
            self.crew_run_start[f] = np.where(ph[f] == ph[f - 1], self.crew_run_start[f - 1], f)

        # Running scoreboard per frame.
        taxi = self.tr.meta["taxi_by_gate"]
        dep_at = tr.jobs_int["departed_at"][-1]
        wu = np.array([max(0, dep_at[j["id"]] - (j["sched_dep"] + taxi.get(j["gate"], C.TAXI_FLOOR_DEFAULT)))
                       if dep_at[j["id"]] != NONE else 0 for j in self.jobs])
        # Target wheels-up per flight (on-time pushback + gate taxi floor), for the
        # survivor-free delay: every flight already due counts, departed or not.
        target = np.array([j["sched_dep"] + taxi.get(j["gate"], C.TAXI_FLOOR_DEFAULT) for j in self.jobs])
        dep_any = np.where(dep_at != NONE, dep_at, 10 ** 9)
        self.score = []
        ret = np.cumsum(sum(tr.reward.values()))
        for f in range(F):
            dep = st[f] == S.DEPARTED
            d = wu[dep]
            due = target < f
            so_far = np.maximum(0, np.minimum(dep_any, f) - target)[due]
            self.score.append(dict(
                delay_all=float(so_far.mean()) if due.any() else None,
                departed=int(dep.sum()),
                cancelled=int((st[f] == S.CANCELLED).sum()),
                on_time=int((d <= 15).sum()),
                mean_wu=float(d.mean()) if len(d) else None,
                expiries=int(tr.jobs_int["respray_count"][f].sum()),
                exp_gate=int(tr.state["n_expiries_gate"][f]), exp_taxi=int(tr.state["n_expiries_taxi"][f]),
                exp_queue=int(tr.state["n_expiries_queue"][f]),
                gal_i=float(tr.jobs_float["fluid_i"][f].sum()), gal_iv=float(tr.jobs_float["fluid_iv"][f].sum()),
                ret=float(ret[f]),
            ))
        self.wu = wu
        self.events = self._build_events()

    def flight(self, j: int) -> str:
        jb = self.jobs[j]
        t = G.wheels_up_label(self.tr.meta["start_min"] + jb["sched_dep"])
        return f"{jb['carrier'] or 'Flight'} {t.replace(':', '')}"

    def gate_label(self, j: int) -> str:
        return C.GATE_LABELS[self.jobs[j]["gate"]]

    def _build_events(self):
        tr, st = self.tr, self.st
        ev = []          # (frame, kind, text)
        serving, regime = tr.crews_int["serving"], tr.crews_int["regime"]
        resp = tr.jobs_int["respray_count"]
        hours = len(tr.meta["wx_trace"])
        for f in range(1, self.F):
            if f % C.MINUTES_PER_HOUR == 0 and f // C.MINUTES_PER_HOUR < hours:
                w = tr.meta["wx_trace"][f // C.MINUTES_PER_HOUR]
                prev = tr.meta["wx_trace"][f // C.MINUTES_PER_HOUR - 1]
                if w["intensity"] != prev["intensity"]:
                    kind = "bad" if w["intensity"] > prev["intensity"] else "good"
                    ev.append((f, kind, f"Weather now {INTENSITY_LABEL[w['intensity']].lower()}, {w['oat_f']:.0f}°F"))
            if tr.state["n_closures"][f] > tr.state["n_closures"][f - 1]:
                ev.append((f, "bad", "Runway closed for plowing"))
            for c in range(self.n_crews):
                if tr.crews_int["n_breakdowns"][f, c] > tr.crews_int["n_breakdowns"][f - 1, c]:
                    ev.append((f, "bad", f"Crew {c + 1} broke down"))
                if tr.crews_int["n_refills"][f, c] > tr.crews_int["n_refills"][f - 1, c]:
                    ev.append((f, "crew", f"Crew {c + 1} heading to refill"))
            for j in range(len(self.jobs)):
                a, b = st[f - 1, j], st[f, j]
                name = self.flight(j)
                if resp[f, j] > resp[f - 1, j]:
                    where = {S.TREATED: "at the gate", S.PUSHED: "while taxiing",
                             S.IN_QUEUE: "in the takeoff queue"}.get(S(a), "")
                    ev.append((f, "bad", f"{name} holdover expired {where}: de-ice again"))
                    continue
                if a == b:
                    continue
                if b == S.IN_SERVICE:
                    cs = [c for c in range(self.n_crews) if serving[f, c] == j]
                    if cs:
                        r = "Type I" if regime[f, cs[0]] == C.REGIME_TYPE_I else "Type I + IV"
                        where = "at the pad" if self.pad else f"at gate {self.gate_label(j)}"
                        ev.append((f, "crew", f"Crew {cs[0] + 1} → {name} {where}, {r}"))
                elif a == S.IN_SERVICE and b in (S.TREATED, S.PUSHED):
                    hot = tr.jobs_float["hot_at_spray"][f, j]
                    ev.append((f, "info", f"{name} de-iced, holdover {hot:.0f} min"))
                elif b == S.TO_PAD:
                    ev.append((f, "info", f"{name} pushed back, taxiing to the pad"))
                elif a == S.TREATED and b == S.PUSHED:
                    ev.append((f, "info", f"{name} pushed back from gate {self.gate_label(j)}"))
                elif b == S.DEPARTED:
                    d = self.wu[j]
                    kind = "good" if d <= 15 else "warn"
                    ev.append((f, kind, f"{name} wheels-up, {'on time' if d <= 0 else f'{d} min late'}"))
                elif a == S.IN_SERVICE and b == S.AWAITING_DEICE:
                    ev.append((f, "bad", f"{name} spray interrupted"))
        last = self.F - 1
        n_c = int((st[last] == S.CANCELLED).sum())
        if n_c:
            ev.append((last, "bad", f"End of window: {n_c} flight{'s' if n_c != 1 else ''} cancelled"))
        return ev

    # Anchors

    def _frame(self, tau):
        f = int(min(max(math.floor(tau), 0), self.F - 1))
        return f, tau - f

    def _taxi_anchor(self, path, start, until, tau, alpha=1.0):
        L = max(until - start, 1e-6)
        u = min(max((tau - start) / L, 0.0), 1.0)
        s = _slow_pushback(path, u)
        x, y = path.point(s)
        return Anchor(x, y, path.heading(s), alpha)

    def job_anchor(self, f: int, j: int, tau: float) -> Anchor:
        tr = self.tr
        s = S(self.st[f, j])
        g = self.jobs[j]["gate"]
        if s == S.CANCELLED:
            if f == 0:
                return Anchor(*G.gate_xy(g), G.gate_heading(g))
            a = self.job_anchor(f - 1, j, tau)
            if self.st[f - 1, j] in (AT_GATE_PAD_MODE if self.pad else AT_GATE_GATE_MODE):
                a = Anchor(a.x, a.y, a.heading, 1.0 if self.gate_show[f, j] else 0.0, a.scale)
            return a
        if s in (AT_GATE_PAD_MODE if self.pad else AT_GATE_GATE_MODE):
            x, y = G.gate_xy(g)
            return Anchor(x, y, G.gate_heading(g), 1.0 if self.gate_show[f, j] else 0.0)
        if s == S.AWAITING_DEICE:                       # pad mode
            x, y = G.pad_stub(int(self.stub_slot[f, j]))
            return Anchor(x, y, 180.0)
        if s == S.IN_SERVICE:                           # pad mode
            k = max(int(tr.jobs_int["served_by"][f, j]), 0)
            x, y = G.pad_bay(k, self.n_crews)
            if tr.crews_int["phase"][f, k] == P.TRAVELING:
                # Rolls into the bay from below-right during the crew's setup, so it
                # never slides across the other bay.
                t0 = int(self.crew_run_start[f, k]) - 1
                t1 = int(tr.crews_int["busy_until"][f, k])
                u = _ease((tau - t0) / max(t1 - t0, 1))
                ex, ey = x + 4.0, G.PAD_BOX[1] - 0.8
                x, y = ex + (x - ex) * u, ey + (y - ey) * u
            return Anchor(x, y, 180.0)
        until = int(tr.jobs_int["pushed_until"][f, j])
        start = int(self.run_start[f, j])
        prev = int(self.run_prev[f, j])
        if s == S.PUSHED:
            qslot = len(tr.queue[f])
            if prev in (S.TREATED, S.READY_AT_GATE):        # released by the ramp this tick
                return self._taxi_anchor(G.outbound(g, qslot), start - 1, until, tau)
            k = int(self.last_crew[f, j])
            return self._taxi_anchor(G.pad_to_hold(max(k, 0), self.n_crews), start, until, tau)
        if s == S.TO_PAD:
            return self._taxi_anchor(G.to_pad(g, int(self.to_pad_slot[f, j])), start - 1, until, tau)
        if s == S.RETURNING:
            path = G.hold_to_pad_stub() if self.pad else G.outbound(g, 0).reversed()
            return self._taxi_anchor(path, start, until, tau)
        if s == S.IN_QUEUE:
            q = tr.queue[f]
            x, y, h = G.queue_point(q.index(j) if j in q else 0)
            return Anchor(x, y, h)
        if s == S.DEPARTED:
            dep = int(tr.jobs_int["departed_at"][f, j])
            u = tau - (dep - 1)
            if u > TAKEOFF_TICKS:
                return Anchor(G.RWY_X1, G.RWY_Y, 0.0, 0.0)
            path = G.takeoff_path()
            lineup = G.HOLD[1] - G.RWY_Y
            if u <= 0.5:
                sarc = lineup * (u / 0.5)
            else:
                v = (u - 0.5) / (TAKEOFF_TICKS - 0.5)
                sarc = lineup + (path.length - lineup) * v * v
            x, y = path.point(sarc)
            alpha = 1.0 - _ease((u - (TAKEOFF_TICKS - 0.7)) / 0.7)
            scale = 1.0 + 0.35 * _ease((u - 1.6) / (TAKEOFF_TICKS - 1.6))
            return Anchor(x, y, path.heading(sarc, w=0.4), alpha, scale)
        x, y = G.gate_xy(g)
        return Anchor(x, y, G.gate_heading(g), 0.0)

    def job_pos(self, j: int, tau: float) -> Anchor:
        f, u = self._frame(tau)
        a = self.job_anchor(f, j, tau)
        if f + 1 >= self.F:
            return a
        b = self.job_anchor(f + 1, j, tau)
        return G.lerp_anchor(a, b, _ease(u))

    def _crew_spot(self, c):
        return (c - (self.n_crews - 1) / 2) * 1.7

    def crew_anchor(self, f: int, c: int, tau: float) -> Anchor:
        tr = self.tr
        ph = P(tr.crews_int["phase"][f, c])
        g = int(tr.crews_int["at_gate"][f, c])
        start = int(self.crew_run_start[f, c]) - 1          # actions apply the tick before
        road = G.service_road()
        if self.pad:
            # Each pad crew owns a bay and parks beside it; setup (TRAVELING) is the
            # aircraft rolling in, not the truck moving.
            bx, by = G.pad_bay(c, self.n_crews)
            side = (bx, by + 2.5)
            if ph != P.REFILLING:
                return Anchor(*side, 180.0)
            # Refilling: out to the fluid store and back within the refill time
            until = int(tr.crews_int["busy_until"][f, c])
            store = (G.FLUID_STORE[0] + 1.6, G.FLUID_STORE[1] + 2.4)
            v = _ease((tau - start) / 2.5) - _ease((tau - (until - 2.5)) / 2.5)
            x, y = side[0] + (store[0] - side[0]) * v, side[1] + (store[1] - side[1]) * v
            return Anchor(x, y, 180.0)

        off = self._crew_spot(c)
        if ph in (P.IDLE, P.OUT_OF_SERVICE):
            x, y = G.truck_at_gate(g, off)
            return Anchor(x, y, 0.0 if G.gate_side(g) == "A" else 180.0)
        if ph == P.SPRAYING:
            x, y = G.truck_at_gate(g, 0.0)
            return Anchor(x, y, 0.0 if G.gate_side(g) == "A" else 180.0)
        origin = int(tr.crews_int["at_gate"][max(start, 0), c])
        if ph == P.TRAVELING:
            until = int(tr.crews_int["busy_until"][f, c])
            dur = max(until - start, 1)
        else:                                               # REFILLING: drive to the depot first
            dur = max(min(C.REFILL_TIME * 0.6, 5), 1)
        s0, s1 = G.road_s(origin), G.road_s(g)
        u = min(max((tau - start) / dur, 0.0), 1.0)
        s = s0 + (s1 - s0) * _ease(u)
        x, y = road.point(s)
        h = road.heading(s, w=0.8) + (180.0 if s1 < s0 else 0.0)
        return Anchor(x, y, h)

    def crew_pos(self, c: int, tau: float) -> Anchor:
        f, u = self._frame(tau)
        a = self.crew_anchor(f, c, tau)
        if f + 1 >= self.F:
            return a
        return G.lerp_anchor(a, self.crew_anchor(f + 1, c, tau), _ease(u))

    # Drawing

    def new_figure(self):
        fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=DPI, facecolor=self.c["bg"])
        return fig

    def draw(self, fig, tau: float, region=(0.0, 0.0, 1.0, 1.0), header=True, panel=True):
        # region: (x0, y0, w, h) of the figure this episode may use.
        x0, y0, w, h = region
        c = self.c
        head_h = 0.075 * h if header else 0.0
        if panel:
            main = fig.add_axes([x0 + 0.004 * w, y0 + 0.005 * h, 0.715 * w, h - head_h - 0.01 * h])
            side = fig.add_axes([x0 + 0.728 * w, y0 + 0.018 * h, 0.262 * w, h - head_h - 0.03 * h])
        else:
            main = fig.add_axes([x0 + 0.004 * w, y0 + 0.005 * h, 0.992 * w, h - head_h - 0.01 * h])
            side = None
        self.draw_scene(main, tau)
        if side is not None:
            self.draw_panel(side, tau)
        if header:
            hx = fig.add_axes([x0, y0 + h - head_h, w, head_h])
            self.draw_header(hx, tau)
        return fig

    # --- header
    def draw_header(self, ax, tau):
        c, m = self.c, self.tr.meta
        ax.set_axis_off()
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.add_patch(Rectangle((0, 0), 1, 1, color=c["panel"], zorder=0))
        ax.plot([0, 1], [0.02, 0.02], color=c["panel_edge"], lw=1.5)
        ax.text(0.012, 0.52, "DeiceBUF", fontfamily=G.FONT_HEAD, fontsize=self._fs(28),
                color=c["text"], va="center")
        ax.text(0.105, 0.52, "Buffalo Niagara International (BUF)", fontfamily=G.FONT_BODY,
                fontsize=self._fs(15), color=c["muted"], va="center")
        mode = "De-icing at a central pad" if self.pad else "De-icing at the gates"
        pol = m["policy_short"]
        ax.text(0.5, 0.52, f"{mode}  ·  {pol} crews", fontfamily=G.FONT_HEAD, fontsize=self._fs(19),
                color=c["text"], va="center", ha="center",
                bbox=dict(boxstyle="round,pad=0.45,rounding_size=0.8", fc=c["bg"], ec=c["panel_edge"], lw=1.2))
        import datetime as dt
        d = dt.date.fromisoformat(m["date"])
        ax.text(0.988, 0.52, f"{d.strftime('%a %d %b %Y')}  ·  {m['preset']} preset  ·  episode {m['episode_id']}",
                fontfamily=G.FONT_BODY, fontsize=self._fs(14), color=c["muted"], va="center", ha="right")

    # airfield
    def draw_scene(self, ax, tau, key=True):
        c = self.c
        ax.set_xlim(0, G.W)
        ax.set_ylim(0, G.H)
        ax.set_aspect("equal")
        ax.set_axis_off()
        ax.add_patch(Rectangle((0, 0), G.W, G.H, color=c["grass"], zorder=0))
        self._draw_static(ax)
        f, _ = self._frame(tau)
        self._draw_runway_state(ax, f, tau)
        self._draw_crews(ax, tau, layer="trucks")
        self._draw_aircraft(ax, tau)
        self._draw_snow(ax, tau)
        self._draw_banners(ax, f)
        if key:
            self._draw_key(ax)

    def _taxiway(self, ax, pts, width=1.7, z=1):
        c = self.c
        xs, ys = zip(*pts)
        ax.plot(xs, ys, color=c["taxi"], lw=width * 7.5 * self.line_scale, solid_capstyle="round", solid_joinstyle="round", zorder=z)
        ax.plot(xs, ys, color=c["taxi_line"], lw=0.9, alpha=0.8, zorder=z + 0.1)

    def _draw_static(self, ax):
        c = self.c
        # Aprons
        ax.add_patch(Rectangle((G.BLD_A[0] - 1, G.T_Y + 1.2), G.BLD_A[2] - G.BLD_A[0] + 6,
                               G.BLD_A[1] - G.T_Y - 1.2, color=c["apron"], zorder=0.5))
        ax.add_patch(Rectangle((G.BLD_B[0] - 4.5, G.BLD_B[3]), G.BLD_B[2] - G.BLD_B[0] + 12,
                               G.N_Y - G.BLD_B[3] - 1.0, color=c["apron"], zorder=0.5))
        # Taxiways
        self._taxiway(ax, [(G.HOLD[0], G.HOLD[1] - 1.5), (G.HOLD[0], G.T_Y), (G.EAST_X, G.T_Y),
                           (G.EAST_X, G.N_Y), (G.BLD_B[0] - 4, G.N_Y)])
        # Hold-short marking
        ax.plot([G.HOLD[0] - 1.4, G.HOLD[0] + 1.4], [G.HOLD[1] - 1.9] * 2, color=c["taxi_line"], lw=2.2, zorder=1.3)
        ax.plot([G.HOLD[0] - 1.4, G.HOLD[0] + 1.4], [G.HOLD[1] - 2.3] * 2, color=c["taxi_line"], lw=1.0,
                ls=(0, (2, 2)), zorder=1.3)
        # Service road
        road = G.service_road().pts
        ax.plot(road[:, 0], road[:, 1], color=c["apron_edge"], lw=4.5 * self.line_scale, solid_capstyle="round",
                solid_joinstyle="round", zorder=0.8)
        ax.plot(road[:, 0], road[:, 1], color=c["faint"], lw=0.7, ls=(0, (4, 4)), zorder=0.85)
        # Runway
        rw = Rectangle((G.RWY_X0, G.RWY_Y - G.RWY_W / 2), G.RWY_X1 - G.RWY_X0, G.RWY_W,
                       color=c["runway"], zorder=1)
        ax.add_patch(rw)
        for x in np.arange(G.RWY_X0 + 9, G.RWY_X1 - 8, 4.0):
            ax.plot([x, x + 2.0], [G.RWY_Y, G.RWY_Y], color=c["runway_mark"], lw=1.2, alpha=0.7, zorder=1.1)
        for x0 in (G.RWY_X0 + 0.6, G.RWY_X1 - 2.6):
            for dy in (-1.2, -0.6, 0.6, 1.2):
                ax.plot([x0, x0 + 2.0], [G.RWY_Y + dy] * 2, color=c["runway_mark"], lw=1.4, zorder=1.1)
        a, b = self.tr.meta["runway_cfg"].split("/")
        ax.text(G.RWY_X0 + 4.6, G.RWY_Y, a, rotation=-90, color=c["runway_mark"], fontsize=self._fs(11),
                fontfamily=G.FONT_HEAD, ha="center", va="center", zorder=1.2)
        ax.text(G.RWY_X1 - 4.4, G.RWY_Y, b, rotation=90, color=c["runway_mark"], fontsize=self._fs(11),
                fontfamily=G.FONT_HEAD, ha="center", va="center", zorder=1.2)
        ax.text(G.RWY_X0 + 1.0, G.RWY_Y + G.RWY_W / 2 + 0.7, f"RUNWAY {self.tr.meta['runway_cfg']}",
                color=c["muted"], fontsize=self._fs(9), fontfamily=G.FONT_HEAD, va="bottom", zorder=1.2)
        # Terminal
        bx0, by0, bx1, by1 = G.BLD_A
        px0, py0, px1, py1 = G.BLD_B
        ax.add_patch(Polygon([(bx0, by0), (bx1, by0), (bx1, by1), (px1, by1), (px1, py1), (px0, py1),
                              (px0, by1), (bx0, by1)], closed=True, fc=c["building"], ec=c["building_edge"],
                             lw=1.4, zorder=2))
        ax.text((bx0 + px0) / 2, (by0 + by1) / 2, "TERMINAL", color=c["building_text"], fontsize=self._fs(10),
                fontfamily=G.FONT_HEAD, ha="center", va="center", alpha=0.8, zorder=2.1)
        for g in range(C.N_GATES):
            x, y = G.gate_xy(g)
            side_a = G.gate_side(g) == "A"
            yb = by0 if side_a else py1
            ax.plot([x, x], [yb, yb + (-0.9 if side_a else 0.9)], color=c["building_edge"], lw=2.2, zorder=1.9)
            ax.text(x, yb + (0.55 if side_a else -0.55), C.GATE_LABELS[g], color=c["building_text"],
                    fontsize=self._fs(9), fontfamily=G.FONT_HEAD, ha="center", va="center", zorder=2.2)
        # Depot / fluid store
        if self.pad:
            fx, fy = G.FLUID_STORE
            self._tank_icon(ax, fx, fy, "FLUID")
        else:
            dx, dy = G.depot_xy()
            self._tank_icon(ax, dx, dy - 2.4, "DEPOT")
        # Pad
        if self.pad:
            x0, y0, x1, y1 = G.PAD_BOX
            ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=1.2",
                                        fc=c["pad"], ec=c["pad_edge"], lw=1.6, zorder=0.9))
            ax.text(x0 + 0.9, y1 - 1.0, "DE-ICING PAD", color=c["pad_edge"], fontsize=self._fs(10.5),
                    fontfamily=G.FONT_HEAD, ha="left", va="center", zorder=1)
            for k in range(self.n_crews):
                bx, by = G.pad_bay(k, self.n_crews)
                ax.add_patch(Rectangle((bx - 2.6, by - 2.4), 5.2, 4.8, fill=False, ec=c["pad_edge"],
                                       lw=0.9, ls=(0, (3, 2)), alpha=0.7, zorder=0.95))
            sx0, sy = G.pad_stub(0)
            ax.add_patch(FancyBboxPatch((sx0 - 2.4, sy - 2.3), 5 * G.PAD_STUB_DX + 1.6, 4.6,
                                        boxstyle="round,pad=0,rounding_size=1.0", fc=c["stub"], ec=c["apron_edge"],
                                        lw=1.0, zorder=0.9))
            ax.text(sx0 + 5 * G.PAD_STUB_DX - 0.6, sy + 3.0, "WAITING FOR THE PAD", color=c["muted"], fontsize=self._fs(9),
                    fontfamily=G.FONT_HEAD, ha="right", va="center", zorder=1)
            # Exit lane under the pad, one short spur per bay (matches scene.pad_to_hold)
            bx_far, _ = G.pad_bay(self.n_crews - 1, self.n_crews)
            self._taxiway(ax, [(bx_far - 6.8, G.PAD_EXIT_Y), (G.HOLD[0], G.PAD_EXIT_Y)], width=1.2, z=0.92)
            for k in range(self.n_crews):
                bx, by = G.pad_bay(k, self.n_crews)
                self._taxiway(ax, [(bx - 3.2, by), (bx - 4.6, G.PAD_EXIT_Y + 1.6), (bx - 6.8, G.PAD_EXIT_Y)],
                              width=0.8, z=0.93)
            self._taxiway(ax, [(sx0 + 2.2, G.T_Y), (sx0, sy + 2.0)], width=1.0, z=0.95)
        ax.text(G.W - 0.8, G.H - 1.2, "Schematic, not to scale. Gate spacing and every time come from the model.",
                color=c["faint"], fontsize=self._fs(8), fontfamily=G.FONT_BODY, ha="right", va="top", zorder=5)

    def _tank_icon(self, ax, x, y, label):
        c = self.c
        for dx in (-0.8, 0.8):
            ax.add_patch(Circle((x + dx, y), 0.75, fc=c["depot"], ec=c["building_edge"], lw=0.8, zorder=1.5))
        ax.text(x, y - 1.5, label, color=c["muted"], fontsize=self._fs(7.5), fontfamily=G.FONT_HEAD, ha="center",
                va="center", zorder=1.6)

    def _draw_runway_state(self, ax, f, tau):
        c, tr = self.c, self.tr
        closed_until = tr.state["runway_closed_until"][f]
        if closed_until > f:
            ax.add_patch(Rectangle((G.RWY_X0, G.RWY_Y - G.RWY_W / 2), G.RWY_X1 - G.RWY_X0, G.RWY_W,
                                   fc=c["closed"], alpha=0.25, hatch="////", ec=c["closed"], lw=0, zorder=1.15))
            ax.text((G.RWY_X0 + G.RWY_X1) / 2, G.RWY_Y, f"CLOSED FOR PLOWING · reopens in {int(closed_until - f)} min",
                    color=c["text"], fontsize=self._fs(11), fontfamily=G.FONT_HEAD, ha="center", va="center", zorder=1.3,
                    bbox=dict(boxstyle="round,pad=0.3", fc=c["closed"], ec="none", alpha=0.85))

    def _plane(self, ax, a: Anchor, size: int, fc, ec, lw=0.7, z=4, alpha=None):
        L = G.PLANE_LEN[size] * a.scale
        pts = _rot(G.plane_outline() * L, a.heading) + (a.x, a.y)
        ax.add_patch(Polygon(pts, closed=True, fc=fc, ec=ec, lw=lw, zorder=z,
                             alpha=a.alpha if alpha is None else alpha, joinstyle="round"))

    def _draw_aircraft(self, ax, tau):
        c, tr = self.c, self.tr
        f, u = self._frame(tau)
        f1 = min(f + 1, self.F - 1)
        for g, n in self.gate_extra[f1 if u > 0.5 else f].items():
            x, y = G.gate_xy(g)
            side_a = G.gate_side(g) == "A"
            ax.text(x + 2.1, y + (1.2 if side_a else -1.2), f"+{n}", color=c["plane_edge"], fontsize=self._fs(10.5),
                    fontfamily=G.FONT_HEAD, ha="center", va="center", zorder=6.5,
                    bbox=dict(boxstyle="round,pad=0.25,rounding_size=0.7", fc=c["late"], ec=c["plane_edge"], lw=0.8))
        for j, jb in enumerate(self.jobs):
            a = self.job_pos(j, tau)
            if a.alpha <= 0.01:
                continue
            s = S(self.st[f, j])
            s_next = S(self.st[f1, j])
            reg = tr.jobs_int["regime_used"][f, j]
            late = tau > jb["sched_dep"] and tr.jobs_int["released_at"][f, j] == NONE and s != S.CANCELLED
            ring = None
            # Fill colour by what is on the aircraft
            if s in (S.BOARDING, S.READY_AT_GATE):
                fc, ec = c["boarding"], c["plane_edge"]
            elif s in (S.AWAITING_DEICE, S.IN_SERVICE, S.TO_PAD):
                fc, ec = c["waiting"], c["waiting_edge"]
            elif s == S.RETURNING:
                fc, ec = c["waiting"], c["returning"]
            elif s == S.CANCELLED:
                fc, ec = c["boarding"], c["cancelled"]
            elif reg != NONE:
                fc = c["type_i"] if reg == C.REGIME_TYPE_I else c["type_iv"]
                ec = c["plane_edge"]
                if s != S.DEPARTED:
                    h0 = tr.jobs_float["hot_remaining"][f, j]
                    h1 = tr.jobs_float["hot_remaining"][f1, j]
                    hot = h0 if s_next == S.DEPARTED else h0 + (h1 - h0) * u
                    full = max(tr.jobs_float["hot_at_spray"][f, j], 1e-6)
                    ring = (max(hot, 0.0), full)
            else:
                fc, ec = c["type_i"], c["plane_edge"]                # departed clean (realistic preset)
            lw = 1.6 if ec in (c["waiting_edge"], c["returning"], c["cancelled"]) else 0.7
            self._plane(ax, a, jb["size"], fc, ec, lw=lw, z=4 + (0.5 if s == S.DEPARTED else 0))
            if ring is not None:
                hot, full = ring
                frac = min(hot / full, 1.0)
                col = c["ring_ok"] if frac > 0.5 else c["ring_warn"] if frac > 0.25 else c["ring_bad"]
                r = G.PLANE_LEN[jb["size"]] * 0.72
                ax.add_patch(Circle((a.x, a.y), r, fill=False, ec=c["faint"], lw=1.0, alpha=0.5 * a.alpha, zorder=3.8))
                ax.add_patch(Wedge((a.x, a.y), r, 90 - 360 * frac, 90, width=0.32, fc=col, ec="none",
                                   alpha=a.alpha, zorder=3.9))
            if s == S.CANCELLED:
                L = G.PLANE_LEN[jb["size"]] * 0.45
                ax.plot([a.x - L, a.x + L], [a.y - L, a.y + L], color=c["cancelled"], lw=2.4, zorder=4.6)
                ax.plot([a.x - L, a.x + L], [a.y + L, a.y - L], color=c["cancelled"], lw=2.4, zorder=4.6)
            if s == S.DEPARTED:
                continue
            # Label
            label = self.flight(j)
            col = c["late"] if late else c["muted"]
            if ring is not None:
                label += f"  {ring[0]:.0f}m"
            on_north = a.y > G.BLD_A[3] and s in AT_GATE_GATE_MODE + AT_GATE_PAD_MODE
            dy = 2.8 if on_north else -2.8
            if s in (S.IN_QUEUE,):
                ax.text(a.x + 2.4, a.y, label, color=col, fontsize=self._fs(8.5), fontfamily=G.FONT_BODY,
                        ha="left", va="center", alpha=a.alpha, zorder=6)
            else:
                ax.text(a.x, a.y + dy, label, color=col, fontsize=self._fs(8.5), fontfamily=G.FONT_BODY,
                        ha="center", va="center", alpha=a.alpha, zorder=6)
        self._draw_crews(ax, tau, layer="spray")

    def _draw_crews(self, ax, tau, layer):
        c, tr = self.c, self.tr
        f, _ = self._frame(tau)
        for k in range(self.n_crews):
            a = self.crew_pos(k, tau)
            ph = P(tr.crews_int["phase"][f, k])
            col = c["crew_oos"] if ph == P.OUT_OF_SERVICE else c["crews"][k % len(c["crews"])]
            if layer == "spray":
                if ph != P.SPRAYING:
                    continue
                j = int(tr.crews_int["serving"][f, k])
                if j == NONE:
                    continue
                pa = self.job_pos(j, tau)
                t0 = int(self.crew_run_start[f, k])
                reg = tr.crews_int["regime"][f, k]
                into_iv = reg == C.REGIME_TYPE_I_IV and (tau - t0) > C.SPRAY_I[self.jobs[j]["size"]]
                fluid = c["type_iv"] if into_iv else c["type_i"]
                d = np.array([pa.x - a.x, pa.y - a.y])
                n = np.linalg.norm(d) + 1e-9
                perp = np.array([-d[1], d[0]]) / n
                spread = G.PLANE_LEN[self.jobs[j]["size"]] * 0.55
                tip = np.array([a.x, a.y]) + d / n * 0.6
                flick = 0.35 + 0.15 * math.sin(tau * 23.0 + k)
                ax.add_patch(Polygon([tip, (pa.x, pa.y) + perp * spread, (pa.x, pa.y) - perp * spread],
                                     closed=True, fc=fluid, ec="none", alpha=flick, zorder=4.7))
                rng = np.random.default_rng(int(tau * 40) + 97 * k)
                pts = tip + np.outer(rng.random(14), d) + np.outer(rng.normal(0, 0.35, 14), perp) * spread
                ax.scatter(pts[:, 0], pts[:, 1], s=3.5, color=fluid, alpha=0.9, lw=0, zorder=4.75)
                continue
            # Trucks
            pts = _rot(G.truck_outline() * 2.1, a.heading) + (a.x, a.y)
            ax.add_patch(Polygon(pts, closed=True, fc=col, ec=c["plane_edge"], lw=0.8, zorder=5, alpha=a.alpha))
            ax.text(a.x, a.y, str(k + 1), color=c["plane_edge"], fontsize=self._fs(8.5),
                    fontfamily=G.FONT_HEAD, ha="center", va="center", zorder=5.1)
            if ph == P.OUT_OF_SERVICE:
                ax.text(a.x, a.y + 1.4, "!", color=c["ring_bad"], fontsize=self._fs(11), fontweight="bold",
                        ha="center", va="center", zorder=5.2)

    def _draw_snow(self, ax, tau):
        c = self.c
        f, u = self._frame(tau)
        wx = self.tr.meta["wx_trace"]
        hr = min(f // C.MINUTES_PER_HOUR, len(wx) - 1)
        n = SNOW_PER_INTENSITY[wx[hr]["intensity"]]
        # Cross-fade over the first two minutes of an hour.
        if hr > 0 and f % C.MINUTES_PER_HOUR < 2:
            prev = SNOW_PER_INTENSITY[wx[hr - 1]["intensity"]]
            v = ((f % C.MINUTES_PER_HOUR) + u) / 2
            n = int(prev + (n - prev) * v)
        if n <= 0:
            return
        p = self._snow[:n]
        fall = 2.2 + 1.4 * p[:, 2]
        y = (p[:, 1] * G.H - fall * tau) % G.H
        x = (p[:, 0] * G.W + 0.9 * np.sin(tau * 0.7 + p[:, 3] * 6.28)) % G.W
        ax.scatter(x, y, s=1.2 + 4.5 * p[:, 3], color=c["snow"], alpha=0.55, lw=0, zorder=7)

    def _draw_banners(self, ax, f):
        c = self.c
        wx = self.tr.meta["wx_trace"]
        hr = min(f // C.MINUTES_PER_HOUR, len(wx) - 1)
        if wx[hr]["intensity"] == C.INTENSITY_HEAVY:
            ax.text(G.W / 2, G.H - 4.0, "HEAVY SNOW: no fluid is certified, de-icing has stopped",
                    color=c["text"], fontsize=self._fs(13), fontfamily=G.FONT_HEAD, ha="center", va="center", zorder=8,
                    bbox=dict(boxstyle="round,pad=0.4", fc=c["closed"], ec="none", alpha=0.9))

    # --- side panel
    def draw_panel(self, ax, tau):
        c, tr, m = self.c, self.tr, self.tr.meta
        f, u = self._frame(tau)
        ax.set_axis_off()
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0,rounding_size=0.02",
                                    fc=c["panel"], ec=c["panel_edge"], lw=1.2, zorder=0))
        L, R = 0.05, 0.95
        head = dict(fontfamily=G.FONT_HEAD, color=c["muted"], fontsize=self._fs(11), va="center")
        body = dict(fontfamily=G.FONT_BODY, va="center")

        # Clock
        ax.text(L, 0.94, G.wheels_up_label(m["start_min"] + tau), fontfamily=G.FONT_HEAD, fontsize=self._fs(42),
                color=c["text"], va="center")
        ax.text(R, 0.955, f"minute {int(tau)} of {m['horizon']}", ha="right", **head)
        ax.text(R, 0.922, "last scheduled departure "
                + G.wheels_up_label(m["start_min"] + m["horizon"] - m["drain"]), ha="right",
                fontsize=self._fs(9), color=c["faint"], **body)
        ax.add_patch(Rectangle((L, 0.885), R - L, 0.006, color=c["grid"], zorder=1))
        ax.add_patch(Rectangle((L, 0.885), (R - L) * min(tau / m["horizon"], 1), 0.006, color=c["muted"], zorder=2))

        # Weather now
        wx = m["wx_trace"]
        hr = min(f // C.MINUTES_PER_HOUR, len(wx) - 1)
        w = wx[hr]
        ax.text(L, 0.845, f"{INTENSITY_LABEL[w['intensity']]}  ·  {w['oat_f']:.0f}°F", fontfamily=G.FONT_HEAD,
                fontsize=self._fs(18), color=c["text"], va="center")
        sep = int(tr.sep_now[f])
        ax.text(R, 0.845, f"1 takeoff / {sep} min", ha="right", fontsize=self._fs(10.5), color=c["muted"], **body)
        h1, h4 = tr.hot_now[f]
        ax.text(L, 0.805, "Holdover if sprayed now", fontsize=self._fs(10.5), color=c["muted"], **body)
        self._pill(ax, L, 0.772, f"Type I  {h1:.0f} min", c["type_i"])
        self._pill(ax, L + 0.36, 0.772, f"Type I + IV  {h4:.0f} min", c["type_iv"])

        # Weather strip
        ax.text(L, 0.728, "Snow over the 6-hour window", fontsize=self._fs(9.5), color=c["faint"], **body)
        n = len(wx)
        bw = (R - L) / n
        ys = 0.685
        for i, ww in enumerate(wx):
            ax.add_patch(Rectangle((L + i * bw + 0.002, ys), bw - 0.004, 0.03, color=c["wx"][ww["intensity"]], zorder=1))
            hour = (m["start_min"] // 60 + i) % 24
            ax.text(L + i * bw + bw / 2, ys - 0.017, f"{hour:02d}:00  {ww['oat_f']:.0f}°", fontsize=self._fs(8.5),
                    color=c["muted"], ha="center", **body)
        px = L + (R - L) * min(tau / m["horizon"], 1)
        ax.plot([px, px], [ys - 0.006, ys + 0.036], color=c["text"], lw=2.2, zorder=3)

        # Scoreboard
        ax.plot([L, R], [0.64, 0.64], color=c["grid"], lw=1)
        sc = self.score[f]
        n_jobs = len(self.jobs)
        final = f == self.F - 1
        cells = [
            ("Departed", f"{sc['departed']}/{n_jobs}", c["text"]),
            ("On time at wheels-up", f"{sc['on_time']}/{sc['departed']}" if sc["departed"] else "–", c["text"]),
            ("Avg wheels-up delay", f"{sc['mean_wu']:.0f} min" if sc["mean_wu"] is not None else "–", c["text"]),
            ("Holdover expiries", f"{sc['expiries']}", c["ring_bad"] if sc["expiries"] else c["text"]),
            ("Fluid, gal (I / IV)", f"{sc['gal_i'] / 1000:.1f}k / {sc['gal_iv']:.0f}", c["text"]),
            ("Cancelled", f"{sc['cancelled']}" if final else "–", c["cancelled"] if sc["cancelled"] else c["text"]),
        ]
        cw = (R - L) / 3
        for i, (lab, val, col) in enumerate(cells):
            cx, cy = L + (i % 3) * cw, 0.6 - (i // 3) * 0.085
            ax.text(cx, cy, val, fontfamily=G.FONT_HEAD, fontsize=self._fs(22), color=col, va="center")
            ax.text(cx, cy - 0.035, lab, fontsize=self._fs(9), color=c["muted"], **body)

        # Crews
        y = 0.4
        ax.plot([L, R], [y + 0.035, y + 0.035], color=c["grid"], lw=1)
        for k in range(self.n_crews):
            ph = P(tr.crews_int["phase"][f, k])
            col = c["crew_oos"] if ph == P.OUT_OF_SERVICE else c["crews"][k % len(c["crews"])]
            ax.add_patch(FancyBboxPatch((L, y - 0.014), 0.05, 0.03, boxstyle="round,pad=0,rounding_size=0.006",
                                        fc=col, ec="none", zorder=2))
            ax.text(L + 0.025, y + 0.001, str(k + 1), fontfamily=G.FONT_HEAD, fontsize=self._fs(12),
                    color=c["plane_edge"], ha="center", va="center", zorder=3)
            job = int(tr.crews_int["serving"][f, k])
            what = PHASE_LABEL[ph]
            if job != NONE:
                reg = tr.crews_int["regime"][f, k]
                what += f"  {self.flight(job)}  ·  {'Type I' if reg == C.REGIME_TYPE_I else 'Type I + IV'}"
            ax.text(L + 0.075, y + 0.001, what, fontsize=self._fs(11.5), color=c["text"], **body)
            ti, tv = tr.crews_float["tank_i"][f, k], tr.crews_float["tank_iv"][f, k]
            self._bar(ax, L + 0.075, y - 0.033, 0.27, ti / C.TANK_I_MAX, c["type_i"], f"{ti:,.0f} gal I")
            self._bar(ax, L + 0.53, y - 0.033, 0.2, tv / C.TANK_IV_MAX, c["type_iv"], f"{tv:,.0f} gal IV")
            y -= 0.075

        # Events
        y += 0.03
        ax.plot([L, R], [y, y], color=c["grid"], lw=1)
        ax.text(L, y - 0.025, "What just happened", **head)
        y -= 0.06
        n_rows = max(3, int((y - 0.02) / 0.031) + 1)
        # An event belongs to the tick it lands on; it fades in during the second half of
        # the interpolation that leads there.
        recent = [e for e in self.events if e[0] <= f or (e[0] == f + 1 and u > 0.5)][-n_rows:][::-1]
        kind_col = {"bad": c["ring_bad"], "good": c["ring_ok"], "warn": c["ring_warn"], "crew": c["text"],
                    "info": c["muted"]}
        for i, (fe, kind, text) in enumerate(recent):
            alpha = 1.0 if i < n_rows - 2 else 0.5
            if fe > f:
                alpha *= _ease((u - 0.5) * 2)
            stamp = G.wheels_up_label(m["start_min"] + fe)
            ax.text(L, y, stamp, fontfamily=G.FONT_MONO, fontsize=self._fs(9.5), color=c["faint"], va="center", alpha=alpha)
            ax.text(L + 0.125, y, text, fontsize=self._fs(10.5), color=kind_col[kind], alpha=alpha, **body)
            y -= 0.031

    def _pill(self, ax, x, y, text, col):
        ax.text(x, y, text, fontfamily=G.FONT_HEAD, fontsize=self._fs(12), color=self.c["plane_edge"], va="center",
                bbox=dict(boxstyle="round,pad=0.3,rounding_size=0.6", fc=col, ec="none"))

    def _bar(self, ax, x, y, w, frac, col, label):
        c = self.c
        ax.add_patch(Rectangle((x, y - 0.006), w, 0.012, color=c["grid"], zorder=1))
        ax.add_patch(Rectangle((x, y - 0.006), w * min(max(frac, 0), 1), 0.012, color=col, zorder=2))
        ax.text(x + w + 0.015, y, label, fontfamily=G.FONT_BODY, fontsize=self._fs(9), color=c["muted"], va="center")

    # Key, drawn in the empty north-west corner of the airfield.
    def _draw_key(self, ax):
        c = self.c
        x0, y0 = 2.5, G.H - 3.5
        ax.text(x0, y0, "HOW TO READ THIS", color=c["muted"], fontsize=self._fs(11), fontfamily=G.FONT_HEAD, va="center", zorder=6)
        txt = dict(color=c["text"], fontsize=self._fs(10), fontfamily=G.FONT_BODY, va="center", zorder=6)
        icon = Anchor(0, 0, 90.0, 1.0, 0.8)
        items = [("Boarding", c["boarding"], c["plane_edge"]),
                 ("Needs de-icing", c["waiting"], c["waiting_edge"]),
                 ("Holdover expired", c["waiting"], c["returning"]),
                 ("De-iced, Type I", c["type_i"], c["plane_edge"]),
                 ("De-iced, Type I + IV", c["type_iv"], c["plane_edge"])]
        dy = 2.9
        for i, (lab, fc, ec) in enumerate(items):
            col, row = divmod(i, 3)
            x, y = x0 + 1.2 + col * 19.0, y0 - 3.0 - row * dy
            self._plane(ax, Anchor(x, y, 90.0, 1.0, 0.8), C.SIZE_NARROWBODY, fc, ec,
                        lw=1.4 if ec != c["plane_edge"] else 0.7, z=6)
            ax.text(x + 2.4, y, lab, **txt)
        x, y = x0 + 1.2 + 19.0, y0 - 3.0 - 2 * dy
        ax.add_patch(Circle((x, y), 1.25, fill=False, ec=c["faint"], lw=1.0, zorder=6))
        ax.add_patch(Wedge((x, y), 1.25, 90 - 360 * 0.62, 90, width=0.3, fc=c["ring_ok"], ec="none", zorder=6))
        ax.text(x + 2.4, y, "Holdover left (ring)", **txt)
        y -= dy
        pts = _rot(G.truck_outline() * 2.2, 0.0) + (x0 + 1.2, y)
        ax.add_patch(Polygon(pts, closed=True, fc=c["crews"][0], ec=c["plane_edge"], lw=0.8, zorder=6))
        ax.text(x0 + 3.6, y, "De-icing truck", **txt)
        ax.text(x0 + 19.0 - 0.4, y, "UA 0830", color=c["late"], fontsize=self._fs(9.5), fontfamily=G.FONT_BODY,
                va="center", zorder=6)
        ax.text(x0 + 19.0 + 5.4, y, "late: past scheduled time", color=c["muted"], fontsize=self._fs(9.5),
                fontfamily=G.FONT_BODY, va="center", zorder=6)

def render_still(trace_path: Path, ticks, out_dir: Path, theme="dark") -> list[Path]:
    tr = EpisodeTrace.load(trace_path)
    r = Renderer(tr, theme)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(trace_path).name.replace(".pkl.gz", "")
    paths = []
    for t in ticks:
        fig = r.new_figure()
        r.draw(fig, float(t))
        p = out_dir / f"{stem}_t{float(t):06.2f}_{theme}.png"
        fig.savefig(p, dpi=DPI, facecolor=fig.get_facecolor())
        plt.close(fig)
        paths.append(p)
    return paths


def main(argv=None):
    ap = argparse.ArgumentParser(description="Render still frames from a DeiceBUF trace")
    ap.add_argument("trace", type=Path)
    ap.add_argument("--tick", type=float, nargs="+", default=[120.0])
    ap.add_argument("--theme", default="dark", choices=list(G.THEMES))
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "viz" / "stills")
    a = ap.parse_args(argv)
    for p in render_still(a.trace, a.tick, a.out, a.theme):
        print(p)


if __name__ == "__main__":
    main()