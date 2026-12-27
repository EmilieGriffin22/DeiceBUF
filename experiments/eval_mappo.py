# Evaluate trained MAPPO runs on the evaluation season (2025) and append the rows to
# results/eval.csv
# Each run folder (results/mappo/{preset}_{mode}_s{seed}/) has run.json and final.pt (the trained policy).

import json
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "envs", ROOT / "agents", ROOT / "experiments"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import constants as C
from env_config import EnvConfig
from deice_env import DeiceBUF
from episode_recorder import append_row
from mappo_policy import MAPPOPolicy
from runner import run_episode


def evaluate_run(run_dir: Path, stamp: str):
    with open(run_dir / "run.json", encoding="utf-8") as f: # Load run info to recreate training run settings other than the seasons
        run = json.load(f)

    # EVALUATION season setup
    env_cfg = getattr(EnvConfig, run["preset"])(seasons=C.EVAL_SEASON, deice_mode=run["mode"])
    env = DeiceBUF(env_cfg)
    MAPPOPolicy.checkpoint_path = run_dir / "final.pt" # Set checkpoint path the policy can build from
    policy = MAPPOPolicy(env)

    # Same run id pattern as always {preset}_{mode}_{split}_{Policy}_{stamp}
    run_id = f"{run['preset']}_{run['mode']}_eval_{run['label']}_{stamp}"
    start = time.time()
    for ep in env._episode_pool:
        # seeds with the episode id so they pair with the heuristics;
        # the policy's sampling is reseeded the same way, so reruns give identical rows
        policy.reseed(int(ep))
        row = run_episode(env, policy, run["label"], int(ep), run_id)
        append_row(row, C.EVAL_RESULTS_PATH)
    print(f"{run_id}: {len(env._episode_pool)} episodes in {time.time() - start:.0f}s")

# Takes run dirs to load in from as arguments
if __name__ == "__main__":
    stamp = f"{datetime.now():%Y%m%d-%H%M}"
    if len(sys.argv) > 1:
        run_dirs = [Path(p) for p in sys.argv[1:]]
    else: # Else run all
        run_dirs = sorted(p for p in (C.RESULTS_DIR / "mappo").iterdir() if (p / "final.pt").exists())

    for run_dir in run_dirs:
        evaluate_run(run_dir, stamp)