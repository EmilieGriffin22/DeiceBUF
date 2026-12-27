# Side-by-side DeiceBUF episodes on one clock: e.g. the same storm with de-icing at
# the gates vs at a central pad, or FCFS vs MAPPO.
#
# The runs must be the same episode (same flights, weather and start time); seed =
# episode id, so they differ only by mode / policy.
#
# CompareRenderer(traces).draw(fig, tau) draws one 1920x1080 frame. Videos go through
# make_video.py, which switches to this renderer when given more than one trace:
#   python visualizer/make_video.py TRACE_GATE TRACE_PAD
# Stills:
#   python visualizer/compare.py TRACE_GATE TRACE_PAD --tick 150 360

import argparse
import datetime as dt
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _p in (ROOT, ROOT / "envs", HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import constants as C
from state import CrewPhase as P
import scene as G
import render as R
from episode_trace import EpisodeTrace, NONE

# Figure layout, fractions of 1080 px (bottom to top)
STRIP = (0.012, 0.205)        # scoreboard under each airfield
SCENE = (0.212, 0.828)
TITLE = (0.832, 0.872)
TIMELINE = (0.878, 0.902)
HEADER = (0.905, 1.0)


def default_title(meta) -> str:
    mode = "De-icing at a central pad" if meta["deice_mode"] == "pad" else "De-icing at the gates"
    return f"{mode}  ·  {meta['policy_short']} crews"


class CompareRenderer:
    def __init__(self, traces: list[EpisodeTrace], theme="dark", titles=None):
        eps = {t.meta["episode_id"] for t in traces}
        if len(eps) != 1:
            raise ValueError(f"side-by-side needs the same episode in every trace, got {sorted(eps)}")
        self.rs = [R.Renderer(t, theme) for t in traces]
        for r in self.rs:
            r.text_scale, r.line_scale = 0.85, 0.69
        self.c = self.rs[0].c
        self.meta = traces[0].meta
        self.titles = titles or [default_title(t.meta) for t in traces]
        self.F = min(r.F for r in self.rs)

    def new_figure(self):
        return plt.figure(figsize=(R.FIG_W, R.FIG_H), dpi=R.DPI, facecolor=self.c["bg"])

    def draw(self, fig, tau):
        n = len(self.rs)
        w = 1.0 / n
        self._header(fig.add_axes([0, HEADER[0], 1, HEADER[1] - HEADER[0]]), tau)
        self._timeline(fig.add_axes([0.012, TIMELINE[0], 0.976, TIMELINE[1] - TIMELINE[0]]), tau)
        best = self._best(tau)
        for i, r in enumerate(self.rs):
            x0 = i * w
            self._title(fig.add_axes([x0 + 0.006, TITLE[0], w - 0.012, TITLE[1] - TITLE[0]]), self.titles[i])
            sc = fig.add_axes([x0 + 0.004, SCENE[0], w - 0.008, SCENE[1] - SCENE[0]])
            r.draw_scene(sc, tau, key=(i == 0))
            self._strip(fig.add_axes([x0 + 0.006, STRIP[0], w - 0.012, STRIP[1] - STRIP[0]]), r, tau, best, i)
        if n > 1:
            for i in range(1, n):
                fig.add_artist(plt.Line2D([i * w, i * w], [STRIP[0], TITLE[1]], color=self.c["panel_edge"], lw=2))
        return fig

    # --- shared parts
    def _header(self, ax, tau):
        c, m = self.c, self.meta
        r0 = self.rs[0]
        f, _ = r0._frame(tau)
        ax.set_axis_off()
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.add_patch(Rectangle((0, 0), 1, 1, color=c["panel"], zorder=0))
        ax.plot([0, 1], [0.01, 0.01], color=c["panel_edge"], lw=1.5)
        ax.text(0.012, 0.64, "DeiceBUF", fontfamily=G.FONT_HEAD, fontsize=26, color=c["text"], va="center")
        d = dt.date.fromisoformat(m["date"])
        ax.text(0.012, 0.25, f"Buffalo Niagara (BUF)  ·  {d.strftime('%a %d %b %Y')}  ·  same storm, same flights",
                fontfamily=G.FONT_BODY, fontsize=12, color=c["muted"], va="center")
        ax.text(0.5, 0.58, G.wheels_up_label(m["start_min"] + tau), fontfamily=G.FONT_HEAD, fontsize=40,
                color=c["text"], ha="center", va="center")
        ax.text(0.5, 0.13, f"minute {int(tau)} of {m['horizon']}", fontfamily=G.FONT_BODY, fontsize=10.5,
                color=c["muted"], ha="center", va="center")
        wx = m["wx_trace"][min(f // C.MINUTES_PER_HOUR, len(m["wx_trace"]) - 1)]
        ax.text(0.988, 0.66, f"{R.INTENSITY_LABEL[wx['intensity']]}  ·  {wx['oat_f']:.0f}°F",
                fontfamily=G.FONT_HEAD, fontsize=19, color=c["text"], ha="right", va="center")
        h1, h4 = r0.tr.hot_now[f]
        ax.text(0.988, 0.24, f"Type I + IV  {h4:.0f} min", fontfamily=G.FONT_HEAD, fontsize=12, color=c["plane_edge"],
                ha="right", va="center", bbox=dict(boxstyle="round,pad=0.3,rounding_size=0.6", fc=c["type_iv"], ec="none"))
        ax.text(0.862, 0.24, f"Type I  {h1:.0f} min", fontfamily=G.FONT_HEAD, fontsize=12, color=c["plane_edge"],
                ha="right", va="center", bbox=dict(boxstyle="round,pad=0.3,rounding_size=0.6", fc=c["type_i"], ec="none"))
        ax.text(0.79, 0.24, "Holdover if sprayed now", fontfamily=G.FONT_BODY, fontsize=11, color=c["muted"],
                ha="right", va="center")

    def _timeline(self, ax, tau):
        c, m = self.c, self.meta
        ax.set_axis_off()
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        wx = m["wx_trace"]
        n = len(wx)
        bw = 1.0 / n
        for i, w in enumerate(wx):
            ax.add_patch(Rectangle((i * bw + 0.001, 0.05), bw - 0.002, 0.9, color=c["wx"][w["intensity"]], zorder=1))
            hour = (m["start_min"] // 60 + i) % 24
            dark = w["intensity"] >= 3
            ax.text(i * bw + 0.008, 0.5, f"{hour:02d}:00   {R.INTENSITY_LABEL[w['intensity']].lower()}, {w['oat_f']:.0f}°F",
                    fontfamily=G.FONT_BODY, fontsize=9.5, color=c["plane_edge"] if dark else c["text"],
                    va="center", zorder=2)
        x = min(tau / m["horizon"], 1.0)
        ax.add_patch(Rectangle((0, 0.05), x, 0.9, color=c["bg"], alpha=0.35, zorder=2.5))
        ax.plot([x, x], [-0.1, 1.1], color=c["text"], lw=2.4, zorder=3, clip_on=False)

    def _title(self, ax, text):
        c = self.c
        ax.set_axis_off()
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.text(0.5, 0.45, text, fontfamily=G.FONT_HEAD, fontsize=18, color=c["text"], ha="center", va="center")

    # Which run is ahead on each headline number at this moment.
    def _best(self, tau):
        rows = []
        for r in self.rs:
            f, _ = r._frame(tau)
            sc = r.score[f]
            rows.append({"departed": sc["departed"], "on_time": sc["on_time"],
                         "delay_all": None if sc["delay_all"] is None else round(sc["delay_all"]), "expiries": sc["expiries"],
                         "cancelled": sc["cancelled"] if f == r.F - 1 else None})
        best = {}
        for k, hi in (("departed", True), ("on_time", True), ("delay_all", False), ("expiries", False),
                      ("cancelled", False)):
            vals = [row[k] for row in rows]
            if any(v is None for v in vals) or len(set(vals)) == 1:
                continue
            target = max(vals) if hi else min(vals)
            best[k] = [i for i, v in enumerate(vals) if v == target]
        return best

    def _strip(self, ax, r, tau, best, i):
        c, tr = self.c, r.tr
        f, u = r._frame(tau)
        ax.set_axis_off()
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0,rounding_size=0.03",
                                    fc=c["panel"], ec=c["panel_edge"], lw=1.2, zorder=0))
        sc = r.score[f]
        final = f == r.F - 1
        n_jobs = len(r.jobs)
        cells = [
            ("departed", "Departed", f"{sc['departed']}/{n_jobs}"),
            ("on_time", "On time at wheels-up", f"{sc['on_time']}" if sc["departed"] else "–"),
            # Every flight already due counts, departed or not (no survivor bias)
            ("delay_all", "Avg delay, all flights due", f"{sc['delay_all']:.0f} min" if sc["delay_all"] is not None else "–"),
            ("expiries", "Holdover expiries", f"{sc['expiries']}"),
            ("cancelled", "Cancelled", f"{sc['cancelled']}" if final else "–"),
        ]
        cw = 0.94 / len(cells)
        for k, (key, lab, val) in enumerate(cells):
            # Green = ahead of the other run; but a non-zero count of failures is
            # never shown as green, even when it is the smaller one.
            col = c["ring_ok"] if i in best.get(key, []) else c["text"]
            if key in ("expiries", "cancelled") and val not in ("0", "–"):
                col = c["ring_bad"]
            cx = 0.03 + k * cw
            ax.text(cx, 0.76, val, fontfamily=G.FONT_HEAD, fontsize=24, color=col, va="center")
            ax.text(cx, 0.55, lab, fontfamily=G.FONT_BODY, fontsize=9.5, color=c["muted"], va="center")
        ax.plot([0.03, 0.97], [0.44, 0.44], color=c["grid"], lw=1)

        # Crews on one line
        x = 0.03
        for k in range(r.n_crews):
            ph = P(tr.crews_int["phase"][f, k])
            colk = c["crew_oos"] if ph == P.OUT_OF_SERVICE else c["crews"][k % len(c["crews"])]
            ax.text(x, 0.31, f" {k + 1} ", fontfamily=G.FONT_HEAD, fontsize=11, color=c["plane_edge"], va="center",
                    bbox=dict(boxstyle="round,pad=0.15,rounding_size=0.3", fc=colk, ec="none"))
            job = int(tr.crews_int["serving"][f, k])
            what = R.PHASE_LABEL[ph]
            if job != NONE:
                reg = tr.crews_int["regime"][f, k]
                what += f"  {r.flight(job)}  ·  {'Type I' if reg == C.REGIME_TYPE_I else 'I + IV'}"
            ax.text(x + 0.04, 0.31, what, fontfamily=G.FONT_BODY, fontsize=11, color=c["text"], va="center")
            x += 0.47

        # Latest event
        recent = [e for e in r.events if e[0] <= f or (e[0] == f + 1 and u > 0.5)]
        if recent:
            fe, kind, text = recent[-1]
            kind_col = {"bad": c["ring_bad"], "good": c["ring_ok"], "warn": c["ring_warn"], "crew": c["text"],
                        "info": c["muted"]}
            alpha = R._ease((u - 0.5) * 2) if fe > f else 1.0
            ax.text(0.03, 0.12, G.wheels_up_label(r.tr.meta["start_min"] + fe), fontfamily=G.FONT_MONO,
                    fontsize=10, color=c["faint"], va="center", alpha=alpha)
            ax.text(0.11, 0.12, text, fontfamily=G.FONT_BODY, fontsize=11, color=kind_col[kind], va="center",
                    alpha=alpha)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Side-by-side still frames from DeiceBUF traces")
    ap.add_argument("traces", type=Path, nargs="+")
    ap.add_argument("--tick", type=float, nargs="+", default=[120.0])
    ap.add_argument("--theme", default="dark", choices=list(G.THEMES))
    ap.add_argument("--titles", nargs="+", default=None)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "viz" / "stills")
    a = ap.parse_args(argv)
    cr = CompareRenderer([EpisodeTrace.load(p) for p in a.traces], a.theme, a.titles)
    a.out.mkdir(parents=True, exist_ok=True)
    stem = compare_stem(a.traces)
    for t in a.tick:
        fig = cr.new_figure()
        cr.draw(fig, float(t))
        p = a.out / f"{stem}_t{float(t):06.2f}_{a.theme}.png"
        fig.savefig(p, dpi=R.DPI, facecolor=fig.get_facecolor())
        plt.close(fig)
        print(p)


def compare_stem(paths) -> str:
    parts = [Path(p).name.replace(".pkl.gz", "") for p in paths]
    ep = parts[0].rsplit("_ep", 1)[-1]
    return "vs_".join(p.rsplit("_ep", 1)[0] + "_" for p in parts) + f"ep{ep}"


if __name__ == "__main__":
    main()
