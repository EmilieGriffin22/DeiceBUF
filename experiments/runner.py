# Shared runner: every policy goes through the SAME loop, so rows are recorded the same way.
#
# Ex. policy definition: policy = PolicyClass(env), with
# select_action(agent_name, observation, state) -> int
#
# Seed = episode id, so policies on the same episode differ only by policy.

import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "envs", ROOT / "agents"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import constants as C
from env_config import EnvConfig
from deice_env import DeiceBUF
from episode_recorder import EpisodeRecorder, append_row


# One episode through the recorder. Returns the recorder's row.
def run_episode(env: DeiceBUF, policy, label: str, episode_id: int,
                run_id: str | None = None) -> dict:
    seed = episode_id
    obs, _ = env.reset(seed=seed, options={"episode_id": episode_id})
    rec = EpisodeRecorder(agent=label, seed=seed, run_id=run_id)
    rec.start(env.state_, env.cfg)
    while env.agents:
        # Every action is chosen from the observation at t before any is applied
        actions = {a: int(policy.select_action(a, obs[a], env.state_)) for a in env.agents}
        obs, rewards, *_ = env.step(actions)
        rec.tick(env.state_, rewards, env.last_reward_terms)
    return rec.finish(env.state_)


# One policy over a list of episodes. Each row is appended as soon as its
# episode finishes.
def run_policy(policy_cls, cfg: EnvConfig, episode_ids, out=C.TRAIN_RESULTS_PATH,
               run_id: str | None = None) -> list[dict]:
    run_id = run_id or datetime.now().strftime("%Y%m%d-%H%M%S")
    env = DeiceBUF(cfg)
    policy = policy_cls(env)
    rows = []
    if episode_ids is None or len(episode_ids) == 0:
        episode_ids = env._episode_pool

    for ep in episode_ids:
        row = run_episode(env, policy, policy_cls.__name__, int(ep), run_id)
        append_row(row, out)
        rows.append(row)
    return rows