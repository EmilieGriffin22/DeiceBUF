# Run many (policy, config, episodes) jobs in parallel and append every row to ONE csv.
# Run ids: "{preset}_{mode}_{split}_{Policy}_{stamp}", e.g. "storms_pad_eval_FCFSPolicy_20261114-1600".
# Sweep runs prefix "sweep_" and add the pad settings.

import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "envs", ROOT / "agents", ROOT / "experiments"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from deice_env import DeiceBUF
from env_config import EnvConfig
from episode_recorder import append_row
from runner import run_episode

# Small data class for tracking workers
@dataclass(frozen=True)
class Job:
    run_id: str
    policy_cls: type
    cfg: EnvConfig


# One job, start to finish, in a worker process. Returns the job and its rows.
def _run_job(job: Job) -> tuple[Job, list[dict]]:
    env = DeiceBUF(job.cfg)
    policy = job.policy_cls(env)
    rows = [run_episode(env, policy, job.policy_cls.__name__, int(ep), job.run_id) # Save the rows, do not concurrent write to a file
            for ep in env._episode_pool]
    return job, rows

# https://docs.python.org/3/library/multiprocessing.html
def run_jobs(jobs: list[Job], out: Path, workers: int = 4) -> None:
    start = time.time()
    print(f"{len(jobs)} runs -> {out}  ({workers} workers)", flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool: # Spawn == The parent process starts a fresh Python interpreter process.
        futures = [pool.submit(_run_job, j) for j in jobs] # All jobs to eventually run
        for done, fut in enumerate(as_completed(futures), 1):
            job, rows = fut.result() # Return result of call
            for row in rows:
                append_row(row, out) # Append to log which the main process owns
            print(f"  [{done}/{len(jobs)}] {job.run_id}: {len(rows)} episodes "
                  f"({time.time() - start:.0f}s elapsed)", flush=True)