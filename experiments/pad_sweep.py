# Pad-timing sensitivity sweep: How does pad mode impact the heurisitc performance?.
# Writes results/sweep.csv. Pair each pad run with the gate run of the same.
# policy by episode_id; the pad settings are in each row's env_config JSON too.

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

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="storms") # Use storms for at least some contention
    ap.add_argument("--runway", nargs="+", type=int, default=[2, 4, 6], help="pad_to_runway values") # Try mutliple values to find where it matters
    ap.add_argument("--setup", nargs="+", type=int, default=[1, 2, 4, 8, 12], help="pad_setup values") # Try mutliple values to find where it matters
    ap.add_argument("--policies", nargs="+", default=list(POLICIES)) # Run both heuristics
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    stamp = f"{datetime.now():%Y%m%d-%H%M}"
    preset = getattr(EnvConfig, args.preset)
    jobs = []
    for p in args.policies:
        name = POLICIES[p].__name__
        # One gate run per policy: gate mode doesn't use any pad setting
        jobs.append(Job(f"sweep_{args.preset}_gate_{name}_{stamp}", POLICIES[p],
                        preset(seasons=C.EVAL_SEASON, deice_mode="gate")))
        for r in args.runway:
            for su in args.setup:
                jobs.append(Job(f"sweep_{args.preset}_pad_r{r}_s{su}_{name}_{stamp}", POLICIES[p],
                                preset(seasons=C.EVAL_SEASON, deice_mode="pad",
                                       pad_to_runway=r, pad_setup=su)))
    run_jobs(jobs, C.SWEEP_RESULTS_PATH, workers=args.workers)