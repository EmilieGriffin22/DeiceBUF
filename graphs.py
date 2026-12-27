# Graphing script for DeiceBUF evaluation results.
# Generates the operational and learning plots.
#
# INPUTS
#   results/eval.csv   -- final evaluation runs of every policy on the EVAL season.
#   results/train.csv  -- one row per TRAINING episode, appended in the order they
#                         were played.
#
# GATE VS PAD
#   compares POLICIES within one mode. Comparisons ACROSS modes go through analysis.py
# RUNNING A POLICY > 1 TIME
#   Files are append-only, every row carries run_id.
#   For each policy, only its MOST RECENT run is used.
#   Use a specific run instead --> pass runs={"FCFSPolicy": "<run_id>", ...}.
# TRAINING SEEDS
#   MAPPO-s0/s1/s2 are drawn as ONE policy, individual seeds appear as black dots/shaded range.
import pickle
import sys
import json
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import constants as C
import analysis as A

sns.set_theme(style="whitegrid")
plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.titlesize": 15
})

DPI = 300
SMOOTH = 200   # Training episodes in the rolling mean on learning curves
SAVE = {"dpi": DPI, "bbox_inches": "tight"}

# Policies that don't learn: reference lines, not curves
REFERENCE_AGENTS = ("FCFSPolicy", "SSTFPolicy")

# FCFS first, then alphabetical, so each policy keeps the same color.
def _agent_order(agents) -> list:
    return sorted(agents, key=lambda a: ("fcfs" not in str(a).lower(), str(a)))

# Settings that don't change episode dynamics; used to help ensure which comparisons are valid
_NOT_DYNAMICS = ("check_invariants", "render_mode")

def _config_key(env_config_json: str) -> str:
    d = json.loads(env_config_json)
    for k in _NOT_DYNAMICS:
        d.pop(k, None)
    return json.dumps(d, sort_keys=True)

def load_results(csv_path: Path = C.EVAL_RESULTS_PATH) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Results file not found at {csv_path}. Run evaluation episodes first via runner.py."
        )
    return A.load(csv_path) # Adds preset, policy family and pad settings

# One run per policy: most recent unless runs= is set
# MUST be under the same environment config.
def select_runs(df: pd.DataFrame, runs: dict | None = None) -> pd.DataFrame:
    runs = dict(runs or {})
    for agent in df["agent"].unique():
        if agent not in runs:
            runs[agent] = df.loc[df["agent"] == agent, "run_id"].iloc[-1]
    keep = pd.Series(False, index=df.index)
    for agent, run_id in runs.items():
        keep |= (df["agent"] == agent) & (df["run_id"].astype(str) == str(run_id))
    out = df[keep].copy()

    configs = out["env_config"].map(_config_key)
    if configs.nunique() > 1:
        raise ValueError("The selected runs used different environment configs")
    for agent, run_id in runs.items():
        n = int((out["agent"] == agent).sum())
        print(f"  {agent}: run {run_id} ({n} episodes)")
    return out

# Training rows, numbered in the order played.
def load_training(csv_path: Path = C.TRAIN_RESULTS_PATH) -> pd.DataFrame | None:
    if not csv_path.exists():
        return None
    df = pd.read_csv(csv_path)
    df["train_episode"] = df.groupby(["agent", "run_id"]).cumcount() + 1
    df["policy"] = df["agent"].map(A.policy_family)
    return df

# Mean paired difference from the baseline for each SEED
def _seed_means_vs(seeds: pd.DataFrame, baseline: str, metrics, key) -> pd.DataFrame:
    base = seeds[seeds["agent"] == baseline].set_index(key)
    n_seeds = seeds.groupby("policy")["agent"].nunique()
    rows = []
    for agent, g in seeds[seeds["agent"] != baseline].groupby("agent"):
        g = g.set_index(key)
        common = g.index.intersection(base.index)
        for m in metrics:
            rows.append({"agent": agent, "policy": A.policy_family(agent), "metric": m,
                         "diff": (g.loc[common, m] - base.loc[common, m]).mean(),
                         "n_seeds": n_seeds[A.policy_family(agent)]})
    return pd.DataFrame(rows, columns=["agent", "policy", "metric", "diff", "n_seeds"])


# Learning curve with the episode difficulty taken out
# every training episode the learner played, minus FCFS on that SAME episode
# random breakdowns still differ
def _plot_paired_learning_curve(train: pd.DataFrame, out_dir: Path, baseline: str = "FCFSPolicy"):
    base = train[train["agent"] == baseline].drop_duplicates("episode_id").set_index("episode_id")
    learners = train[~train["agent"].isin(REFERENCE_AGENTS)]
    if base.empty or learners.empty:
        return
    cols = {"return_total": "Total return", "departed_rate": "Departed rate"}
    d = learners.sort_values(["agent", "run_id", "train_episode"]).copy()
    for col in cols:
        d[col] = d[col].to_numpy() - base[col].reindex(d["episode_id"]).to_numpy()
        d[col] = (d.groupby(["agent", "run_id"])[col]
                  .transform(lambda s: s.rolling(SMOOTH, min_periods=SMOOTH).mean()))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, (col, label) in zip(axes, cols.items()):
        sns.lineplot(data=d, x="train_episode", y=col, hue="policy", palette=_palette(d["policy"].unique()),
                     errorbar=("pi", 100), ax=ax)
        ax.axhline(0, color=policy_color(baseline), linestyle="--", linewidth=1.5, label=baseline)
        # Other heuristics as a reference: their mean gap to the baseline on the training episodes
        for agent in REFERENCE_AGENTS:
            if agent == baseline or not (train["agent"] == agent).any():
                continue
            ref = train[train["agent"] == agent].drop_duplicates("episode_id").set_index("episode_id")[col]
            ax.axhline((ref - base[col]).mean(), color=policy_color(agent), linestyle="--", linewidth=1.2,
                       label=f"{agent} (mean on training episodes)")
        ax.set_title(f"{label} minus {baseline}, same episode ({SMOOTH}-episode rolling mean)")
        ax.set_xlabel("Training Episode")
        ax.set_ylabel(f"{label} minus {baseline}")
        ax.legend()
    fig.tight_layout()
    plt.savefig(out_dir / "learning_curve_vs_fcfs.png", **SAVE)
    plt.close()


def generate_plots(df: pd.DataFrame, train: pd.DataFrame | None = None,
                   out_dir: Path = C.RESULTS_DIR):
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = df                  # One row per (seed, episode): for the seed dots
    df = A.pool_seeds(df)       # One row per (policy, episode): MAPPO seeds averaged
    agents = _agent_order(df["agent"].unique())
    print(f"Agents: {agents}")

    if len(agents) > 1: #Policy comparison
        # Paired on (episode_id, seed): both policies played the identical episode.
        name = next((a for a in agents if "fcfs" in str(a).lower()), agents[0])
        key = ["episode_id", "seed"]
        base = df[df["agent"] == name].set_index(key)
        comparisons = {"departed_rate": "Departed rate", "wu_otp15_rate": "On time at wheels-up (≤15 min)",
                       "mean_wu_delay": "Mean wheels-up delay (min)"}
        records = []
        for agent in agents:
            if agent == name:
                continue
            other = df[df["agent"] == agent].set_index(key)
            common = other.index.intersection(base.index)
            for m in comparisons:
                diff = other.loc[common, m] - base.loc[common, m]
                for (ep, _), d, day in zip(common, diff, base.loc[common, "date"]):
                    if pd.notna(d):
                        records.append({"agent": agent, "metric": m, "diff": d, "date": day})

        if records:
            diff_df = pd.DataFrame(records)
            fig, axes = plt.subplots(1, len(comparisons), figsize=(4.5 * len(comparisons), 4.5))
            order = [a for a in agents if a != name]
            seed_dots = _seed_means_vs(seeds, name, comparisons, key)
            for ax, (m, label) in zip(axes, comparisons.items()):
                sub = diff_df[diff_df["metric"] == m]
                sns.barplot(data=sub, x="agent", y="diff", hue="agent", legend=False, order=order,
                            units="date", errorbar=("ci", 95), palette=_palette(order), ax=ax)
                # One dot per training seed if > 1
                dots = seed_dots[(seed_dots["metric"] == m) & (seed_dots["n_seeds"] > 1)]
                if len(dots):
                    ax.scatter(dots["policy"].map(order.index), dots["diff"], color="black", s=14,
                               zorder=3, label="individual seeds")
                    ax.legend(fontsize=9)
                ax.axhline(0, color="black", linestyle="--", linewidth=1)
                ax.set_title(label)
                ax.set_xlabel("")
                ax.set_ylabel(f"Difference from {name}")
            fig.suptitle("Policy Comparison (paired episodes, 95% CI)")
            fig.tight_layout()
            plt.savefig(out_dir / "policy_comparison.png", **SAVE)
        plt.close("all")

    if "load_factor" in df.columns: #Capacity Frontier
        fig, ax = plt.subplots(figsize=(9, 5))
        bins = [0.0, 0.7, 0.8, 0.9, 1.0, np.inf]
        labels = ["<70%", "70-80%", "80-90%", "90-100%", "100%+"]
        banded = df.assign(load_band=pd.cut(df["load_factor"], bins=bins, labels=labels,
                                            include_lowest=True))
        sns.lineplot(data=banded, x="load_band", y="departed_rate", hue="agent", hue_order=agents,
                     palette=_palette(agents), marker="o", linewidth=2.5, ax=ax)
        # How many episodes sit in each band
        counts = banded.groupby("load_band", observed=False)["episode_id"].nunique()
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels([f"{l}\n(n={counts[l]})" for l in labels])
        ax.set_title("Capacity Frontier")
        ax.set_xlabel("Load Factor")
        ax.set_ylabel("Departed Rate")
        ax.set_ylim(0, 1.05)
        plt.savefig(out_dir / "capacity_frontier.png", **SAVE)
        plt.close()

    if train is not None and len(train): #Learning Curves
        # x is the training episode number within each run
        # Each run is smoothed; several runs
        # of the same policy (diff seeds) are drawn as their mean, shaded min to max over seeds.
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        is_ref = train["agent"].isin(REFERENCE_AGENTS)
        reference = train[is_ref]
        smoothed = train[~is_ref].sort_values(["agent", "run_id", "train_episode"]).copy()
        for col in ("return_total", "departed_rate"):
            smoothed[col] = (smoothed.groupby(["agent", "run_id"])[col]
                             .transform(lambda s: s.rolling(SMOOTH, min_periods=SMOOTH).mean()))
        for ax, col, label in ((axes[0], "return_total", "Total Return"),
                               (axes[1], "departed_rate", "Departed Rate")):
            learner_names = smoothed["policy"].unique()
            sns.lineplot(data=smoothed, x="train_episode", y=col, hue="policy", palette=_palette(learner_names),
                         errorbar=("pi", 100), ax=ax) # pi 100 = full range over seeds
            # Heuristics don't learn: their mean over the SAME training episodes.
            for agent, value in reference.groupby("agent")[col].mean().items():
                ax.axhline(value, linestyle="--", linewidth=1.2, color=policy_color(agent),
                           label=f"{agent} (mean on training episodes)")
            ax.set_title(f"{label} Learning Curve ({SMOOTH}-episode rolling mean)")
            ax.set_xlabel("Training Episode")
            ax.set_ylabel(label)
            ax.legend()
        fig.tight_layout()
        plt.savefig(out_dir / "learning_curves.png", **SAVE)
        plt.close()
        _plot_paired_learning_curve(train, out_dir)
    else:
        print("  no training file: skipping learning curves and fluid choice")

    cancel_cols = ["n_cancelled_unserved", "n_cancelled_in_service", "n_cancelled_treated", "n_cancelled_released"] #Why aircraft didnt leave
    if all(c in df.columns for c in cancel_cols):
        fig, ax = plt.subplots(figsize=(9, 5))
        summary = df.groupby("agent")[cancel_cols].mean()
        summary.columns = ["Unserved", "In Service", "Treated", "Released Late"]
        summary.plot(kind="bar", stacked=True, colormap="viridis", ax=ax, figsize=(9, 5))
        ax.set_title("Why Aircraft Didn't Leave")
        ax.set_xlabel("Policy")
        ax.set_ylabel("Mean Count per Episode")
        plt.xticks(rotation=0)
        plt.legend(title="Cancellation Cause", bbox_to_anchor=(1.02, 1), loc="upper left")
        plt.tight_layout()
        plt.savefig(out_dir / "cancellation_reasons.png", **SAVE)
        plt.close()

    coord_cols = ["n_collisions", "refill_overlap_ticks", "idle_with_work_ticks"] #Coordination Failures
    if all(c in df.columns for c in coord_cols):
        fig, ax = plt.subplots(figsize=(9, 5))
        summary_coord = df.groupby("agent")[coord_cols].mean().reset_index()
        melted_coord = summary_coord.melt(id_vars="agent", value_vars=coord_cols, var_name="Failure Type", value_name="Count / Ticks")
        melted_coord["Failure Type"] = melted_coord["Failure Type"].map({
            "n_collisions": "Collisions",
            "refill_overlap_ticks": "Refill Overlap Ticks",
            "idle_with_work_ticks": "Idle with Work Ticks"
        })
        sns.barplot(data=melted_coord, x="agent", y="Count / Ticks", hue="Failure Type", palette="magma", ax=ax)
        ax.set_title("Coordination Failures")
        ax.set_xlabel("Policy")
        ax.set_ylabel("Mean per Episode")
        plt.savefig(out_dir / "coordination_failures.png", **SAVE)
        plt.close()

    phase_cols = ["crew_idle_ticks", "crew_travel_ticks", "crew_spray_ticks", "crew_refill_ticks", "crew_oos_ticks"] #Crew State Pie Chart
    if all(c in df.columns for c in phase_cols):
        n_agents = len(agents)
        labels = ["Idle", "Traveling", "Spraying", "Refilling", "Out of service"]
        fig, axes = plt.subplots(1, max(1, n_agents), figsize=(5 * n_agents, 5.5))
        if n_agents == 1:
            axes = [axes]
        for i, agent in enumerate(agents):
            # Sum ticks across episodes, then take shares
            agent_data = df[df["agent"] == agent][phase_cols].sum()
            # Legend instead of slice labels: the two ~3% slices' labels collide
            wedges, _, _ = axes[i].pie(agent_data, autopct="%1.1f%%", pctdistance=0.78,
                                       startangle=140, colors=sns.color_palette("pastel"))
            axes[i].set_title(f"Crew States in {agent}")
        fig.legend(wedges, labels, loc="lower center", ncol=len(labels), frameon=False)
        fig.tight_layout(rect=(0, 0.08, 1, 0.95))
        plt.savefig(out_dir / "crew_state_pie_charts.png", **SAVE)
        plt.close()

    learners = train[~train["agent"].isin(REFERENCE_AGENTS)] if train is not None else None
    if learners is not None and len(learners) and "n_sprays_type_i" in learners.columns: #fluid choice over training
        # Learners only, heuristics fluid choice is fixed rule
        fig, ax = plt.subplots(figsize=(9, 5))
        t = learners.sort_values(["agent", "run_id", "train_episode"]).copy()
        total = t["n_sprays_type_i"] + t["n_sprays_type_i_iv"]
        t["type_i_share"] = np.where(total > 0, t["n_sprays_type_i"] / total.where(total > 0, 1), np.nan)
        t["type_i_share"] = (t.groupby(["agent", "run_id"])["type_i_share"]
                             .transform(lambda s: s.rolling(SMOOTH, min_periods=SMOOTH).mean())) # Adjustable smoothing
        sns.lineplot(data=t, x="train_episode", y="type_i_share", hue="policy",
                     palette=_palette(t["policy"].unique()), errorbar=("pi", 100), ax=ax)
        ax.set_title(f"Fluid Choice over Training ({SMOOTH}-episode rolling mean)")
        ax.set_xlabel("Training Episode")
        ax.set_ylabel("Share of Type I-only Sprays")
        ax.set_ylim(-0.05, 1.05)
        plt.savefig(out_dir / "fluid_choice_over_training.png", **SAVE)
        plt.close()
    print("DONE!")

# GATE v. PAD Comparison
MODE_COLORS = {"gate": "#8F36C2", "pad": "#292CFF"} # Purple (gate) and blue (pad)
_SET2 = sns.color_palette("Set2")   # [!] policies never share the gate/pad colors, https://seaborn.pydata.org/tutorial/color_palettes.html
# Fixed per policy FAMILY, so policy is the same color in every figure
POLICY_COLORS = {"FCFSPolicy": _SET2[0], "SSTFPolicy": _SET2[1], "MAPPO": _SET2[2]}

def policy_color(agent):
    family = A.policy_family(agent)
    if family not in POLICY_COLORS: # A new policy gets the next unused Set2 colour
        POLICY_COLORS[family] = _SET2[len(POLICY_COLORS) % len(_SET2)]
    return POLICY_COLORS[family]

def _palette(agents) -> dict:
    return {a: policy_color(a) for a in agents}
PRESET_ORDER = ("simple", "storms", "full", "realistic", "contended")


def _presets(values) -> list:
    return [p for p in PRESET_ORDER if p in set(values)] + sorted(set(values) - set(PRESET_ORDER)) # Allow not in list of presets jic

# Sweep -> Pad mode time setting sweep results if present, compared against FCFS
def plot_mode_comparison(eval_df: pd.DataFrame, sweep_df: pd.DataFrame | None = None,
                         out_dir: Path = C.RESULTS_DIR / "plots" / "comparison",
                         policy: str = "FCFSPolicy"):
    # eval_df / sweep_df: analysis.latest_runs(analysis.load(...))
    out_dir.mkdir(parents=True, exist_ok=True)
    gaps = A.gate_vs_pad(eval_df) # Pad minus gate, per preset, policy and metric, at the default pad settings (seeds pooled)
    seed_gaps = A.gate_vs_pad(eval_df, pool=False) # Same, one row per seed: the dots
    seed_gaps["family"] = seed_gaps["policy"].map(A.policy_family)
    runs = A.run_summary(A.pool_seeds(eval_df[~eval_df["sweep"]])) # All actual non-sweep runs, seeds pooled

    # 1) Pad minus gate, paired, with day-level bootstrap CIs
    if len(gaps):
        presets = _presets(gaps["preset"]) # load right presets
        policies = _agent_order(gaps["policy"].unique())
        fig, axes = plt.subplots(1, len(A.GAP_METRICS), figsize=(4.8 * len(A.GAP_METRICS), 4.5))
        width = 0.8 / len(policies)
        for ax, (metric, label) in zip(axes, A.GAP_METRICS.items()):
            for k, pol in enumerate(policies):
                sub = gaps[(gaps["metric"] == metric) & (gaps["policy"] == pol)].set_index("preset").reindex(presets) #  pair by
                x = np.arange(len(presets)) + (k - (len(policies) - 1) / 2) * width
                err = np.vstack([sub["gap"] - sub["ci_low"], sub["ci_high"] - sub["gap"]]) # ci error
                ax.bar(x, sub["gap"], width, yerr=err, capsize=4, label=pol, color=policy_color(pol))
                # Individual seeds as dots if more than one
                dots = seed_gaps[(seed_gaps["metric"] == metric) & (seed_gaps["family"] == pol)]
                dots = dots[dots.groupby("preset")["policy"].transform("nunique") > 1] # Only presets with > 1 seed
                if len(dots):
                    ax.scatter(x[[presets.index(p) for p in dots["preset"]]], dots["gap"], color="black",
                               s=12, zorder=3, label="individual seeds")
            ax.axhline(0, color="black", linewidth=1)
            ax.set_xticks(range(len(presets)))
            ax.set_xticklabels(presets)
            ax.set_title(label)
            ax.set_ylabel("Pad minus gate")
        axes[0].legend()
        fig.suptitle("Centralized pad vs gate de-icing (paired episodes, 95% CI over days)")
        fig.tight_layout()
        plt.savefig(out_dir / "gate_vs_pad.png", **SAVE)
        plt.close()

    # 2) Where the delay goes, on time at pushback vs at wheels-up
    r = runs[runs["policy"] == policy]
    if len(r):
        presets = _presets(r["preset"])
        fig, ax = plt.subplots(figsize=(9, 5))
        width = 0.2
        for k, (mode, col, hatch) in enumerate((("gate", "pushback_otp15_rate", ""),
                                                ("gate", "wu_otp15_rate", "//"),
                                                ("pad", "pushback_otp15_rate", ""),
                                                ("pad", "wu_otp15_rate", "//"))):
            vals = r[r["mode"] == mode].set_index("preset").reindex(presets)[col]
            x = np.arange(len(presets)) + (k - 1.5) * width
            ax.bar(x, vals, width, color=MODE_COLORS[mode], hatch=hatch, edgecolor="white",
                   label=f"{mode}: {'pushback' if col.startswith('pushback') else 'wheels-up'}")
        ax.set_xticks(range(len(presets)))
        ax.set_xticklabels(presets)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("On time (≤15 min late)")
        ax.set_title(f"On time at pushback vs at wheels-up ({policy})")
        ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.08), frameon=False)
        plt.savefig(out_dir / "otp_pushback_vs_wheels_up.png", **SAVE)
        plt.close()

    # 3) Mechanism: fluid choice and where holdover expires
    if len(r):
        presets = _presets(r["preset"])
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
        width = 0.38
        for k, mode in enumerate(("gate", "pad")):
            vals = r[r["mode"] == mode].set_index("preset").reindex(presets)
            x = np.arange(len(presets)) + (k - 0.5) * width
            axes[0].bar(x, vals["type_i_share"], width, color=MODE_COLORS[mode], label=mode)
            bottom = np.zeros(len(presets))
            for col, shade, name in (("exp_gate", 1.0, "at gate"), ("exp_taxi", 0.65, "taxiing"),
                                     ("exp_queue", 0.35, "in runway queue")):
                axes[1].bar(x, vals[col], width, bottom=bottom, color=MODE_COLORS[mode], alpha=shade,
                            label=f"{mode}: {name}")
                bottom += vals[col].to_numpy()
        for ax in axes:
            ax.set_xticks(range(len(presets)))
            ax.set_xticklabels(presets)
        axes[0].set_ylim(0, 1.05)
        axes[0].set_ylabel("Share of sprays using Type I only")
        axes[0].set_title("Fluid choice")
        axes[0].legend()
        axes[1].set_ylabel("Expiries per episode")
        axes[1].set_title("Where holdover runs out")
        axes[1].legend(fontsize=9, loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
        fig.suptitle(f"Why the pad wins ({policy})")
        fig.tight_layout()
        plt.savefig(out_dir / "mechanism.png", **SAVE)
        plt.close()

    # 4) Sweep = how slow would the pad have to be before the gates catch up?
    if sweep_df is not None and len(sweep_df):
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
        for ax, metric, label in ((axes[0], "mean_wu_delay", "Mean wheels-up delay (min)"),
                                  (axes[1], "departed_rate", "Departed rate")):
            grid, gate = A.sweep_grid(sweep_df, metric, policy)
            for k, (runway, row) in enumerate(grid.iterrows()):
                ax.plot(row.index, row.values, marker="o", color=sns.color_palette("rocket", len(grid))[k],
                        label=f"pad to runway {runway:g} min")
            ax.axhline(gate, color="black", linestyle="--", linewidth=2, label="gate de-icing")
            ax.set_xticks(grid.columns)
            ax.set_xlabel("Crew setup per aircraft at the pad (min)")
            ax.set_ylabel(label)
            ax.set_title(label)
        axes[0].legend()
        fig.suptitle(f"Pad timing sensitivity ({policy}, {sweep_df['preset'].iloc[0]}, evaluation season)")
        fig.tight_layout()
        plt.savefig(out_dir / "pad_sweep.png", **SAVE)
        plt.close()
    print(f"Mode comparison plots -> {out_dir}")
