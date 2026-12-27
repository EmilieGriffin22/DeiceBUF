# Heuristic baselines: every (preset, mode, policy) on the
# training seasons (-> train.csv, reference lines for learning curves) and on the
# evaluation season (-> eval.csv, the comparisons).
# Replaces fcfs_run.py / sstf_run.py.

import argparse
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "envs", ROOT / "agents", ROOT / "experiments"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import constants as C
from env_config import EnvConfig
from greedy_fcfs import FCFSPolicy
from sstf_heuristics import SSTFPolicy
from batch import Job, run_jobs

POLICIES = {"FCFS": FCFSPolicy, "SSTF": SSTFPolicy}
SPLITS = {"train": (C.TRAINING_SEASONS, C.TRAIN_RESULTS_PATH),
          "eval": (C.EVAL_SEASON, C.EVAL_RESULTS_PATH)}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--presets", nargs="+", default=["simple", "storms", "full"]) # Can add additional configs later if we get there with MAPPO
    ap.add_argument("--modes", nargs="+", default=["gate", "pad"])
    ap.add_argument("--policies", nargs="+", default=list(POLICIES))
    ap.add_argument("--splits", nargs="+", default=list(SPLITS))
    ap.add_argument("--workers", type=int, default=4) # Number of parallel worker processes
    args = ap.parse_args()

    stamp = f"{datetime.now():%Y%m%d-%H%M}" # Timestamp for de-duping any future runs
    for split in args.splits:
        seasons, out = SPLITS[split]
        jobs = [Job(run_id=f"{preset}_{mode}_{split}_{POLICIES[p].__name__}_{stamp}",
                    policy_cls=POLICIES[p],
                    cfg=getattr(EnvConfig, preset)(seasons=seasons, deice_mode=mode))
                for preset in args.presets for mode in args.modes for p in args.policies]
        run_jobs(jobs, out, workers=args.workers)