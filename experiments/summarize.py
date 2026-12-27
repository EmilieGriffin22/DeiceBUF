# Print the summary tables (paired gaps, confidence intervals, seed pooling)

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
import constants as C
import analysis as A

def _show(title: str, table: pd.DataFrame, out: Path | None, name: str):
    print(f"\n=== {title} ===")
    print(table.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    if out is not None: # Save as CSV always
        out.mkdir(parents=True, exist_ok=True)
        table.to_csv(out / f"{name}.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", action='store_true') # Should sweep be included
    ap.add_argument("--split", choices=["eval", "train"], default="eval")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    path = C.EVAL_RESULTS_PATH if args.split == "eval" else C.TRAIN_RESULTS_PATH
    df = A.latest_runs(A.load(path)) # Load latest runs

    runs = A.run_summary(df).sort_values(["preset", "mode", "policy"])
    _show(f"Runs ({path.name}, means per episode)", runs.drop(columns=["run_id"]), args.out, "runs")

    if df["agent"].nunique() > df["policy"].nunique(): # A learner has more than one seed
        pooled = A.run_summary(A.pool_seeds(df)).sort_values(["preset", "mode", "policy"])
        _show("Policies (training seeds averaged per episode)", pooled.drop(columns=["run_id"]),
              args.out, "runs_pooled")

    # Gap tables for accross seeds
    gaps = A.gate_vs_pad(df)
    if len(gaps):
        _show("Pad minus gate (paired episodes, 95% CI resampling days)",
              gaps.drop(columns=["label"]), args.out, "gate_vs_pad")

    vs_fcfs = A.vs_baseline(df, "FCFSPolicy")
    if len(vs_fcfs):
        _show("Policy minus FCFS, same preset and mode (paired episodes, 95% CI resampling days)",
              vs_fcfs.drop(columns=["label"]), args.out, "vs_fcfs")

    if args.sweep and C.SWEEP_RESULTS_PATH.exists():
        sweep = A.latest_runs(A.load(C.SWEEP_RESULTS_PATH))
        for policy in sorted(sweep["agent"].unique()):
            for metric in ("mean_wu_delay", "departed_rate"):
                grid, gate = A.sweep_grid(sweep, metric, policy) # Gate -> just gate mode
                print(f"\n=== Sweep: {metric}, {policy}  (gate = {gate:.3f}) ===")
                print("rows: pad_to_runway, columns: pad_setup")
                print(grid.to_string(float_format=lambda x: f"{x:.3f}"))
                if args.out is not None:
                    grid.to_csv(args.out / f"sweep_{metric}_{policy}.csv")