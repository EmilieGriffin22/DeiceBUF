# Episode traces for the visualizer.
#
# record_trace() runs ONE episode through the same loop as experiments/runner.run_episode
# (seed = episode id, MAPPO sampling reseeded per episode) and keeps a compact copy of
# the state after every tick. Rendering reads only the trace, never the env, so the
# look of a video can change without re-simulating and two runs of the same episode
# can be played side by side.
#
# The env is READ ONLY here. Nothing in envs/ is imported for writing or patched.
#
# Frame k is the state with s.t == k: frame 0 comes from reset(), frame k from the
# k-th step(). Arrays are (n_frames, n_jobs) or (n_frames, n_crews).
#
# CLI:
#   python visualizer/episode_trace.py --preset storms --mode gate --policy fcfs --episode 1234
#   python visualizer/episode_trace.py ... --policy mappo --run results/mappo/storms_gate_s0

import argparse
import gzip
import json
import pickle
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "envs", ROOT / "agents", ROOT / "experiments"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import constants as C
import observations as OBS
from deice_env import DeiceBUF, _tables
from env_config import EnvConfig
from episode_recorder import EpisodeRecorder
from state import JobStatus, wheels_up_delay

TRACE_VERSION = 1
NONE = -1          # Stand-in for None in the integer arrays
TRACE_DIR = ROOT / "results" / "viz" / "traces"

JOB_INT_FIELDS = ("status", "regime_used", "served_by", "pushed_until", "respray_count",
                  "released_at", "departed_at")
JOB_FLOAT_FIELDS = ("hot_remaining", "hot_at_spray", "fluid_i", "fluid_iv")
CREW_INT_FIELDS = ("at_gate", "phase", "busy_until", "serving", "regime",
                   "n_refills", "n_breakdowns")
CREW_FLOAT_FIELDS = ("tank_i", "tank_iv")
STATE_FIELDS = ("n_departed", "n_expiries", "n_expiries_gate", "n_expiries_taxi",
                "n_expiries_queue", "n_resprays", "n_closures", "runway_closed_until",
                "next_takeoff", "snow_since_plow")
REWARD_TERMS = ("departure", "delay", "cancellation", "expiry", "fluid", "waiting")


@dataclass
class EpisodeTrace:
    meta: dict                      # Episode, config, policy and static per-job info
    jobs_int: dict                  # field -> int32 (n_frames, n_jobs)
    jobs_float: dict                # field -> float32 (n_frames, n_jobs)
    crews_int: dict                 # field -> int32 (n_frames, n_crews)
    crews_float: dict               # field -> float32 (n_frames, n_crews)
    state: dict                     # field -> (n_frames,)
    queue: list                     # list[list[int]], runway queue per frame, front first
    reward: dict                    # term -> float32 (n_frames,); 0 at frame 0
    hot_now: np.ndarray             # (n_frames, 2) predicted HOT per regime at this frame
    sep_now: np.ndarray             # (n_frames,) runway separation at this frame
    row: dict = field(default_factory=dict)   # EpisodeRecorder row for the same run

    @property
    def n_frames(self) -> int:
        return len(self.queue)

    @property
    def horizon(self) -> int:
        return self.meta["horizon"]

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(path, "wb") as f:
            pickle.dump({"version": TRACE_VERSION, "trace": self}, f, protocol=pickle.HIGHEST_PROTOCOL)
        return path

    @staticmethod
    def load(path: Path) -> "EpisodeTrace":
        with gzip.open(path, "rb") as f:
            blob = pickle.load(f)
        if blob.get("version") != TRACE_VERSION:
            raise ValueError(f"{path} is trace version {blob.get('version')}, expected {TRACE_VERSION}")
        return blob["trace"]


# ---------------------------------------------------------------------------------------
# Policies

def make_policy(env: DeiceBUF, policy: str, run_dir: Path | None = None):
    policy = policy.lower()
    if policy == "fcfs":
        from greedy_fcfs import FCFSPolicy
        return FCFSPolicy(env), "FCFSPolicy", "FCFS"
    if policy == "sstf":
        from sstf_heuristics import SSTFPolicy
        return SSTFPolicy(env), "SSTFPolicy", "SSTF"
    if policy == "mappo":
        if run_dir is None:
            raise ValueError("--policy mappo needs --run <results/mappo/...>")
        from mappo_policy import MAPPOPolicy
        run_dir = Path(run_dir)
        with open(run_dir / "run.json", encoding="utf-8") as f:
            run = json.load(f)
        MAPPOPolicy.checkpoint_path = run_dir / "final.pt"
        return MAPPOPolicy(env), run["label"], "MAPPO"
    raise ValueError(f"unknown policy {policy!r} (fcfs, sstf, mappo)")


def make_config(preset: str, mode: str, seasons=C.EVAL_SEASON) -> EnvConfig:
    return getattr(EnvConfig, preset)(seasons=tuple(seasons), deice_mode=mode)


# ---------------------------------------------------------------------------------------
# Recording

# Carrier code per job. Rebuilds the env's own selection (_build_jobs) from the same
# tables with the same expression, so job ids line up; the gate check below proves it.
def _job_carriers(env: DeiceBUF, jobs) -> list[str]:
    flights, episodes, _ = _tables()
    row = episodes[episodes["episode_id"] == env.state_.episode_id].iloc[0]
    lo = (row["_day"] - C.EPOCH).days * C.MINUTES_PER_DAY + int(row["start_min"])
    hi = lo + env.cfg.arrival_window
    sel = flights[(flights["abs_min"] >= lo) & (flights["abs_min"] < hi)].sort_values("abs_min")
    if len(sel) != len(jobs) or any(int(g) != j.gate for g, j in zip(sel["gate"], jobs)):
        return ["" for _ in jobs]           # Doesn't line up: no labels rather than wrong ones
    return [str(c) for c in sel["carrier_mkt"]]


def _episode_meta(env: DeiceBUF, preset: str, policy_label: str, policy_short: str,
                  run_dir: Path | None) -> dict:
    s = env.state_
    _, episodes, _ = _tables()
    row = episodes[episodes["episode_id"] == s.episode_id].iloc[0]
    carriers = _job_carriers(env, s.jobs)
    gate_to_pad = {g: max(1, int(s.taxi_by_gate.get(g, C.TAXI_FLOOR_DEFAULT)) - s.pad_to_runway + s.pad_detour)
                   for g in range(C.N_GATES)}
    return {
        "episode_id": int(s.episode_id),
        "date": str(row["_day"].date()),
        "season": int(row["season"]) if "season" in row else None,
        "start_min": int(s.start_min),
        "runway_cfg": s.cfg,
        "horizon": int(env.cfg.horizon),
        "drain": int(env.cfg.drain),
        "preset": preset,
        "deice_mode": env.cfg.deice_mode,
        "n_crews": int(env.cfg.n_crews),
        "policy": policy_label,
        "policy_short": policy_short,
        "run_dir": str(run_dir) if run_dir else None,
        "env_config": env.cfg.to_dict(),
        "wx_trace": [dict(w) for w in s.wx_trace],
        "taxi_by_gate": {int(g): int(v) for g, v in s.taxi_by_gate.items()},
        "gate_to_pad": gate_to_pad,
        "pad_to_runway": int(s.pad_to_runway),
        "pad_setup": int(s.pad_setup),
        "weather_impacts_runway": bool(s.weather_impacts_runway),
        "enable_runway_closures": bool(env.cfg.enable_runway_closures),
        "jobs": [{"id": j.id, "gate": j.gate, "size": j.size, "sched_dep": j.sched_dep,
                  "ready_at": j.ready_at, "carrier": carriers[j.id]} for j in s.jobs],
    }


def _opt(v) -> int:
    return NONE if v is None else int(v)


def _snapshot(s, buf: dict) -> None:
    for name in JOB_INT_FIELDS:
        buf["jobs_int"][name].append([_opt(getattr(j, name)) for j in s.jobs])
    for name in JOB_FLOAT_FIELDS:
        buf["jobs_float"][name].append([float(getattr(j, name)) for j in s.jobs])
    for name in CREW_INT_FIELDS:
        buf["crews_int"][name].append([_opt(getattr(c, name)) for c in s.crews])
    for name in CREW_FLOAT_FIELDS:
        buf["crews_float"][name].append([float(getattr(c, name)) for c in s.crews])
    for name in STATE_FIELDS:
        buf["state"][name].append(float(getattr(s, name)))
    buf["queue"].append(list(s.queue))
    buf["hot_now"].append([OBS.predicted_hot(s.intensity, s.oat_f, r)
                           for r in (C.REGIME_TYPE_I, C.REGIME_TYPE_I_IV)])
    buf["sep_now"].append(OBS.runway_sep(s))


def record_trace(preset: str, mode: str, policy: str, episode_id: int,
                 run_dir: Path | None = None, seasons=None) -> EpisodeTrace:
    if seasons is None:
        _, episodes, _ = _tables()
        seasons = (int(episodes.loc[episodes["episode_id"] == episode_id, "season"].iloc[0]),)
    env = DeiceBUF(make_config(preset, mode, seasons))
    pol, label, short = make_policy(env, policy, run_dir)

    # Exactly runner.run_episode, plus a snapshot per tick.
    if hasattr(pol, "reseed"):
        pol.reseed(int(episode_id))
    obs, _ = env.reset(seed=episode_id, options={"episode_id": episode_id})
    rec = EpisodeRecorder(agent=label, seed=episode_id, run_id="viz")
    rec.start(env.state_, env.cfg)

    buf = {"jobs_int": {k: [] for k in JOB_INT_FIELDS}, "jobs_float": {k: [] for k in JOB_FLOAT_FIELDS},
           "crews_int": {k: [] for k in CREW_INT_FIELDS}, "crews_float": {k: [] for k in CREW_FLOAT_FIELDS},
           "state": {k: [] for k in STATE_FIELDS}, "queue": [], "hot_now": [], "sep_now": [],
           "reward": {k: [0.0] for k in REWARD_TERMS}}
    meta = _episode_meta(env, preset, label, short, run_dir)
    _snapshot(env.state_, buf)

    while env.agents:
        actions = {a: int(pol.select_action(a, obs[a], env.state_)) for a in env.agents}
        obs, rewards, *_ = env.step(actions)
        rec.tick(env.state_, rewards, env.last_reward_terms)
        _snapshot(env.state_, buf)
        for k in REWARD_TERMS:
            buf["reward"][k].append(float(getattr(env.last_reward_terms, k)))

    row = rec.finish(env.state_)
    return EpisodeTrace(
        meta=meta,
        jobs_int={k: np.asarray(v, dtype=np.int32) for k, v in buf["jobs_int"].items()},
        jobs_float={k: np.asarray(v, dtype=np.float32) for k, v in buf["jobs_float"].items()},
        crews_int={k: np.asarray(v, dtype=np.int32) for k, v in buf["crews_int"].items()},
        crews_float={k: np.asarray(v, dtype=np.float32) for k, v in buf["crews_float"].items()},
        state={k: np.asarray(v, dtype=np.float32) for k, v in buf["state"].items()},
        queue=buf["queue"],
        reward={k: np.asarray(v, dtype=np.float32) for k, v in buf["reward"].items()},
        hot_now=np.asarray(buf["hot_now"], dtype=np.float32),
        sep_now=np.asarray(buf["sep_now"], dtype=np.int32),
        row=row,
    )


# ---------------------------------------------------------------------------------------
# Accuracy check: what the video will show must equal what the recorder (and eval.csv) say.

def trace_summary(tr: EpisodeTrace) -> dict:
    last = tr.n_frames - 1
    status = tr.jobs_int["status"][last]
    departed_at = tr.jobs_int["departed_at"][last]
    taxi = tr.meta["taxi_by_gate"]
    wu = []
    for j in tr.meta["jobs"]:
        if departed_at[j["id"]] != NONE:
            # Clipped at zero like the recorder: an early departure doesn't offset a late one
            wu.append(max(0, departed_at[j["id"]] - (j["sched_dep"] + taxi.get(j["gate"], C.TAXI_FLOOR_DEFAULT))))
    return {
        "n_jobs": len(tr.meta["jobs"]),
        "n_departed": int((status == JobStatus.DEPARTED).sum()),
        "n_cancelled": int((status == JobStatus.CANCELLED).sum()),
        "n_expiries": int(tr.jobs_int["respray_count"][last].sum()),
        "n_expiries_gate": int(tr.state["n_expiries_gate"][last]),
        "n_expiries_taxi": int(tr.state["n_expiries_taxi"][last]),
        "n_expiries_queue": int(tr.state["n_expiries_queue"][last]),
        "mean_wu_delay": float(np.mean(wu)) if wu else None,
        "return_total": float(sum(v.sum() for v in tr.reward.values())),
    }


def _close(a, b, tol=1e-3) -> bool:
    if a is None or b is None or (isinstance(b, float) and np.isnan(b)):
        return (a is None) == (b is None or (isinstance(b, float) and np.isnan(b)))
    return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(b)))


# Compares the trace with its own recorder row, and with eval.csv when that run exists.
# Returns a list of mismatch strings; empty means the trace is faithful.
def verify(tr: EpisodeTrace, eval_csv: Path | None = C.EVAL_RESULTS_PATH) -> list[str]:
    summ = trace_summary(tr)
    problems = []
    for k, v in summ.items():
        if k in tr.row and not _close(v, tr.row[k]):
            problems.append(f"recorder {k}: trace {v} vs row {tr.row[k]}")
    if tr.row.get("n_departed") is not None and tr.state["n_departed"][-1] != tr.row["n_departed"]:
        problems.append("state.n_departed disagrees with the row")

    if eval_csv is not None and Path(eval_csv).exists():
        import pandas as pd
        d = pd.read_csv(eval_csv)
        m = d[(d["agent"] == tr.meta["policy"]) & (d["episode_id"] == tr.meta["episode_id"])
              & (d["deice_mode"] == tr.meta["deice_mode"])
              & d["run_id"].str.startswith(f"{tr.meta['preset']}_{tr.meta['deice_mode']}_")]
        if len(m):
            ref = m.iloc[-1]
            for k in ("n_departed", "n_cancelled", "n_expiries", "mean_wu_delay", "return_total"):
                if k in ref and not _close(summ[k], ref[k]):
                    problems.append(f"eval.csv {k}: trace {summ[k]} vs eval.csv {ref[k]}")
    return problems


def default_trace_path(preset, mode, policy_label, episode_id) -> Path:
    return TRACE_DIR / f"{preset}_{mode}_{policy_label}_ep{episode_id}.pkl.gz"


def main(argv=None):
    p = argparse.ArgumentParser(description="Record one DeiceBUF episode for the visualizer")
    p.add_argument("--preset", default="storms", choices=["simple", "storms", "full", "realistic", "contended"])
    p.add_argument("--mode", default="gate", choices=["gate", "pad"])
    p.add_argument("--policy", default="fcfs", choices=["fcfs", "sstf", "mappo"])
    p.add_argument("--run", type=Path, help="MAPPO run folder (results/mappo/<preset>_<mode>_s<seed>)")
    p.add_argument("--episode", type=int, required=True)
    p.add_argument("--out", type=Path)
    a = p.parse_args(argv)

    tr = record_trace(a.preset, a.mode, a.policy, a.episode, a.run)
    out = a.out or default_trace_path(a.preset, a.mode, tr.meta["policy"], a.episode)
    tr.save(out)
    s = trace_summary(tr)
    print(f"{out}  ({tr.n_frames} frames, {s['n_jobs']} flights, {s['n_departed']} departed, "
          f"{s['n_cancelled']} cancelled, {s['n_expiries']} expiries)")
    problems = verify(tr)
    print("verify: OK" if not problems else "verify: MISMATCH\n  " + "\n  ".join(problems))
    return 0 if not problems else 1


if __name__ == "__main__":
    # Re-import under the real module name so pickled traces load from anywhere
    import episode_trace
    sys.exit(episode_trace.main())
