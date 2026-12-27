# RUN IDS
#   "{preset}_{mode}_{split}_{Policy}_{stamp}"           e.g. storms_pad_eval_FCFSPolicy_20261114-1801
#   "sweep_{preset}_pad_r{runway}_s{setup}_{Policy}_{stamp}" / "sweep_{preset}_gate_{Policy}_{stamp}"

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import constants as C

N_BOOT = 2000
CI = 0.95

# Metrics compared across modes.
GAP_METRICS = {
    "departed_rate": "Departed rate",
    "mean_wu_delay": "Mean wheels-up delay (min)",
    "wu_otp15_rate": "On time at wheels-up (<=15 min)",
}

# Load log file into data frame
def load(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df["preset"] = df["run_id"].astype(str).map(_preset_from_run_id)
    cfg = df["env_config"].map(json.loads)
    df["pad_to_runway"] = cfg.map(lambda d: d.get("pad_to_runway"))
    df["pad_setup"] = cfg.map(lambda d: d.get("pad_setup"))
    df["sweep"] = df["run_id"].astype(str).str.startswith("sweep_") # Was this from the heuristic sweep?
    df["policy"] = df["agent"].map(policy_family) # MAPPO-s0/s1/s2 -> MAPPO
    return df


# Training seeds of one learner share a family name
def policy_family(agent) -> str:
    return re.sub(r"-s\d+$", "", str(agent)) # regex like MAPPO-s0, get rid of the -s* part

def _preset_from_run_id(run_id: str) -> str:
    parts = run_id.split("_")
    return parts[1] if parts[0] == "sweep" else parts[0] # Sweep has extra prfefix

# de-dup
def latest_runs(df: pd.DataFrame) -> pd.DataFrame:
    # Keep only the most recent run of each
    # (preset, mode, policy/agent, pad settings) combination.
    key = ["preset", "deice_mode", "agent", "pad_to_runway", "pad_setup"]
    last = (df.drop_duplicates(subset=key + ["run_id"], keep="last")
              .drop_duplicates(subset=key, keep="last")["run_id"])
    return df[df["run_id"].isin(set(last))].copy()


# Average the training seeds of each learner into ONE row per episode.
def pool_seeds(df: pd.DataFrame) -> pd.DataFrame:
    key = ["preset", "deice_mode", "policy", "pad_to_runway", "pad_setup", "episode_id"]
    numeric = [c for c in df.select_dtypes("number").columns if c not in key] # not same accross seeds
    how = {c: "mean" for c in numeric}
    how.update({c: "first" for c in df.columns if c not in key and c not in numeric}) # Text based columns, mean doesnt make sense
    how["run_id"] = lambda s: "+".join(s.unique())   # Keeps pooled runs traceable
    how["agent"] = "nunique"                         # Becomes n_seeds below
    out = df.groupby(key, dropna=False, sort=False).agg(how).reset_index()
    out = out.rename(columns={"agent": "n_seeds"})
    out["agent"] = out["policy"]
    return out

# Per-sum summary stats
def run_summary(df: pd.DataFrame) -> pd.DataFrame:
    # One row per run. Rates and delays are means over episodes.
    rows = []
    for run_id, g in df.groupby("run_id", sort=False): # After latest_runs ids are unique
        sprays = g["n_sprays_type_i"].sum() + g["n_sprays_type_i_iv"].sum()
        rows.append({
            "preset": g["preset"].iloc[0],
            "mode": g["deice_mode"].iloc[0],
            "policy": g["agent"].iloc[0],
            "pad_to_runway": g["pad_to_runway"].iloc[0] if g["deice_mode"].iloc[0] == "pad" else None, # Not valid in gate mode
            "pad_setup": g["pad_setup"].iloc[0] if g["deice_mode"].iloc[0] == "pad" else None, # Not valid in gate mode
            "episodes": len(g),
            "departed_rate": g["departed_rate"].mean(), # All are logged > 1 per run (per episode)
            "cancelled": g["n_cancelled"].mean(),
            "mean_wu_delay": g["mean_wu_delay"].mean(),
            "wu_otp15_rate": g["wu_otp15_rate"].mean(),
            "pushback_otp15_rate": g["otp15_rate"].mean(),
            "exp_gate": g["n_expiries_gate"].mean(),
            "exp_taxi": g["n_expiries_taxi"].mean(),
            "exp_queue": g["n_expiries_queue"].mean(),
            "type_i_share": g["n_sprays_type_i"].sum() / sprays if sprays else np.nan, # Avoid div by 0
            "gal_per_departure": (g["gal_type_i"].sum() + g["gal_type_iv"].sum()) / max(g["n_departed"].sum(), 1),
            "crew_busy_frac": g["crew_busy_frac"].mean(),
            "collisions": g["n_collisions"].mean(),
            "run_id": run_id,
        })
    return pd.DataFrame(rows)


# Episode-level pairs between two runs for parameter metric
# Returns episode_id, date, value_a, value_b, diff = b - a.
# Drops where either is absent
def paired(df: pd.DataFrame, a: pd.Series, b: pd.Series, metric: str) -> pd.DataFrame:
    left = df.loc[a, ["episode_id", "date", metric]].set_index("episode_id")
    right = df.loc[b, ["episode_id", metric]].set_index("episode_id")
    out = left.join(right, lsuffix="_a", rsuffix="_b", how="inner").dropna()
    out = out.rename(columns={f"{metric}_a": "a", f"{metric}_b": "b"})
    out["diff"] = out["b"] - out["a"]
    return out.reset_index()

# Mean episode diff and its confidence interval resampling over days to get interval
def day_bootstrap_ci(pairs: pd.DataFrame, seed: int = 0) -> tuple[float, float, float]:
    by_day = pairs.groupby("date")["diff"].agg(["sum", "count"])
    sums, counts = by_day["sum"].to_numpy(), by_day["count"].to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(sums), size=(N_BOOT, len(sums)))
    boot = sums[idx].sum(axis=1) / counts[idx].sum(axis=1) # sample means
    lo, hi = np.quantile(boot, [(1 - CI) / 2, 1 - (1 - CI) / 2]) # computes the q-th quantile of an array along a specified axis, .025/.975
    return float(pairs["diff"].mean()), float(lo), float(hi)

# Pad minus gate, per preset, policy and metric, at the default pad settings
# pool=True -> learner seeds averaged per episode plus per-seed gap spread
# pool=False -> one row per seed
def gate_vs_pad(df: pd.DataFrame, pool: bool = True) -> pd.DataFrame:
    d = df[~df["sweep"]] # Not sweep runs bc they don't use the default settings
    if pool:
        d = pool_seeds(d)
    rows = []
    for (preset, policy), g in d.groupby(["preset", "agent"]):
        gate = (d["preset"] == preset) & (d["agent"] == policy) & (d["deice_mode"] == "gate") # pair by preset/policy
        pad = (d["preset"] == preset) & (d["agent"] == policy) & (d["deice_mode"] == "pad")
        if not gate.any() or not pad.any():
            continue
        for metric, label in GAP_METRICS.items():
            p = paired(d, gate, pad, metric)
            mean, lo, hi = day_bootstrap_ci(p)
            better = (p["diff"] < 0) if metric == "mean_wu_delay" else (p["diff"] > 0) # Less delay is good,
            rows.append({"preset": preset, "policy": policy, "metric": metric, "label": label,
                         "gate": p["a"].mean(), "pad": p["b"].mean(),
                         "gap": mean, "ci_low": lo, "ci_high": hi,
                         "pad_better_share": better.mean(), "tied_share": (p["diff"] == 0).mean(),
                         "episodes": len(p), "days": p["date"].nunique()})
    out = pd.DataFrame(rows)
    if pool and len(out):
        out = _add_seed_spread(out, gate_vs_pad(df, pool=False), ["preset", "policy", "metric"])
    return out


# Policy minus a baselin paired on episodes
# Same pool option as gate_vs_pad
def vs_baseline(df: pd.DataFrame, baseline: str = "FCFSPolicy", pool: bool = True) -> pd.DataFrame:
    d = df[~df["sweep"]]
    if pool:
        d = pool_seeds(d)
    rows = []
    for (preset, mode), g in d.groupby(["preset", "deice_mode"]):
        base = (d["preset"] == preset) & (d["deice_mode"] == mode) & (d["agent"] == baseline)
        if not base.any():
            continue
        for policy in g["agent"].unique():
            if policy == baseline:
                continue
            other = (d["preset"] == preset) & (d["deice_mode"] == mode) & (d["agent"] == policy)
            for metric, label in GAP_METRICS.items():
                p = paired(d, base, other, metric)
                mean, lo, hi = day_bootstrap_ci(p)
                better = (p["diff"] < 0) if metric == "mean_wu_delay" else (p["diff"] > 0)
                rows.append({"preset": preset, "mode": mode, "policy": policy, "metric": metric, "label": label,
                             "baseline": p["a"].mean(), "value": p["b"].mean(),
                             "gap": mean, "ci_low": lo, "ci_high": hi,
                             "better_share": better.mean(), "tied_share": (p["diff"] == 0).mean(),
                             "episodes": len(p), "days": p["date"].nunique()})
    out = pd.DataFrame(rows)
    if pool and len(out):
        out = _add_seed_spread(out, vs_baseline(df, baseline, pool=False), ["preset", "mode", "policy", "metric"])
    return out

# the smallest and largest gap among the individual seeds.
def _add_seed_spread(pooled: pd.DataFrame, per_seed: pd.DataFrame, key: list) -> pd.DataFrame:
    per_seed = per_seed.assign(policy=per_seed["policy"].map(policy_family))
    spread = (per_seed.groupby(key)["gap"]
              .agg(n_seeds="count", seed_min="min", seed_max="max").reset_index())
    return pooled.merge(spread, on=key, how="left")


# pad_to_runway x pad_setup table of the metric's episode mean, plus the gate value
def sweep_grid(df: pd.DataFrame, metric: str = "mean_wu_delay", policy: str = "FCFSPolicy"
               ) -> tuple[pd.DataFrame, float]:
    d = df[df["sweep"] & (df["agent"] == policy)]
    gate = d.loc[d["deice_mode"] == "gate", metric].mean()
    pad = d[d["deice_mode"] == "pad"]
    grid = pad.pivot_table(index="pad_to_runway", columns="pad_setup", values=metric, aggfunc="mean")
    return grid, float(gate)