# Train MAPPO on DeiceBUF.
# Loop:
#   Collect: reset every env copy, play ONE full episode (360 ticks) in each, DeiecBUF doesn't truncate
#   GAE: compute advantages + returns for the whole batch, once
#   Update: PPO epochs over the batch (MAPPO.update), settings in MAPPOConfig dataclass
#   then throw batch away --> collect again with updated policy.
#
# Training episodes come from the TRAINING seasons only (2023, 2024)
#
# Episodes written to results/train.csv through EpisodeRecorder
# so graphs.py can do learning curves
#
# python experiments/train_mappo.py --preset storms --mode gate --seed 0

import argparse
import json
import pickle
import random
import sys
import time
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "envs", ROOT / "agents"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np
import torch

import constants as C
from env_config import EnvConfig
from deice_env import DeiceBUF
from episode_recorder import EpisodeRecorder, append_row
from mappo import MAPPOConfig, ActorCriticNetwork, RolloutBuffer, MAPPO


# PPO hyperparameters live in MAPPOConfig, train parameters here
@dataclass(frozen=True)
class TrainConfig:
    preset: str = "storms"           # EnvConfig preset name
    mode: str = "gate"               # gate or pad
    checkpoint_every: int = 50       # Save checkpoint every X updates, -1 = final only
    progress_print: int = 10         # Print progress every Y updates
    device: str = "cpu"              # The networks are small, env is the slow thing

    # Where checkpoints, history and run.json go
    def run_dir(self, seed) -> Path:
        return C.RESULTS_DIR / "mappo" / f"{self.preset}_{self.mode}_s{seed}"

    # Label used for this run's rows in the recorder files
    @staticmethod
    def label(seed) -> str:
        return f"MAPPO-s{seed}"


# Turn the env's per-agent dicts to arrays for buffer/network
def stack_crews(obs_dict, info_dict, crews):
    obs = np.stack([obs_dict[a] for a in crews])                       # (n_crews, obs_size)
    mask = np.stack([info_dict[a]["action_mask"] for a in crews])      # (n_crews, n_actions)
    return obs, mask


# Owns the env copies and the buffer.
# Design:
# No vector env
# Rollout is  one full episode per copy, all start/end together
# Feeds an EpisodeRecorder
class RolloutCollector:
    def __init__(self, env_cfg, mappo_cfg, run_id, label):
        self.envs = [DeiceBUF(env_cfg) for _ in range(mappo_cfg.n_envs)]
        self.crews = [f"{C.CREW_PREFIX}{i}" for i in range(env_cfg.n_crews)] # Follow env naming convention
        self.config = mappo_cfg
        self.run_id = run_id
        self.label = label

        # Sizes come from the env
        env0 = self.envs[0]
        self.obs_size = int(env0.observation_space(self.crews[0]).shape[0]) # Crew agents have same observation space
        self.n_actions = int(env0.action_space(self.crews[0]).n) # Crew agents have same number of actions
        self.state_size = int(env0.state_space.shape[0])

        # Param order: T, E, n_crews, crew_obs_size, n_actions, state_size
        self.buffer = RolloutBuffer(mappo_cfg.rollout_len, mappo_cfg.n_envs, len(self.crews),
                                    self.obs_size, self.n_actions, self.state_size)
        self.global_step = 0       # Env ticks summed across copies
        self.episodes_done = 0

    # Play one full episode in every copy and fill the buffer.
    # Returns recorder rows
    def collect(self, agent, iteration):
        E, T = self.config.n_envs, self.config.rollout_len # rollout len -> 360 ticks for one ep

        # Reset every copy; seed picks which training episode it gets, make it
        # different for every (run seed, iteration, copy) but still reproducible.
        base_seed = (self.config.seed or 0) * 1_000_000 + iteration * E # E is number envs
        obs_dicts, info_dicts, recorders = [], [], []

        # Initialize each of the n_envs
        for e, env in enumerate(self.envs):
            obs, info = env.reset(seed=base_seed + e)
            obs_dicts.append(obs)
            info_dicts.append(info)
            rec = EpisodeRecorder(agent=self.label, seed=base_seed + e, run_id=self.run_id) # Each env has its own recorder + rows
            rec.start(env.state_, env.cfg)
            recorders.append(rec)

        # For a whole episode (T = 360 ticks)
        for t in range(T):
            # Gather inputs from every copy: obs (E, n_crews, 35), mask (E, n_crews, 12), state (E, 119)
            # Convert to stacked shape the network needs
            obs, mask = zip(*[stack_crews(obs_dicts[e], info_dicts[e], self.crews) for e in range(E)])
            obs, mask = np.stack(obs), np.stack(mask)
            state = np.stack([env.state() for env in self.envs])

            # Get actions/values from mappo (actor critic network)
            actions, log_probs, values = agent.act(obs, mask, state)

            rewards = np.zeros(E, dtype=np.float32)
            dones = np.zeros(E, dtype=np.float32)
            for e, env in enumerate(self.envs): # For each of the n_envs
                action_dict = {a: int(actions[e, i]) for i, a in enumerate(self.crews)} # Get the actions for THIS env
                next_obs, reward_dict, _, _, next_info = env.step(action_dict) # dont need to worry about term/trunc
                recorders[e].tick(env.state_, reward_dict, env.last_reward_terms)

                rewards[e] = next(iter(reward_dict.values()))   # Shared reward
                dones[e] = float(not env.agents)                 # Agents list empties when done
                obs_dicts[e], info_dicts[e] = next_obs, next_info

            # The buffer stores the SCALED reward, recorder tracks real/raw
            self.buffer.add(t, obs, mask, actions, log_probs, state, values,
                            rewards * self.config.reward_scale, dones)
            self.global_step += E # Move forward E steps for E copies

        # Every copy must have finished its episode exactly at the last tick
        assert all(not env.agents for env in self.envs), "rollout_len must equal the episode length"
        self.episodes_done += E
        return [rec.finish(env.state_) for rec, env in zip(recorders, self.envs)] # Return recorder rows

# Cant forget a seed this way
def set_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# Returns a history dict for graphing:
# per update: step, critic loss, actor loss, entropy, approx KL, clip fraction, active share,
#             mean episode reward and *departure rate of that batch*
def train(train_cfg: TrainConfig, mappo_cfg: MAPPOConfig) -> dict:
    seed = mappo_cfg.seed or 0 #  Agent seed from agent config
    set_seeds(seed)
    run_dir = train_cfg.run_dir(seed) # set-up run dir
    run_dir.mkdir(parents=True, exist_ok=True)
    label = train_cfg.label(seed)
    run_id = f"{train_cfg.preset}_{train_cfg.mode}_train_{label}_{datetime.now():%Y%m%d-%H%M}" # follow pattern reading the recorder needs

    # Training seasons only
    env_cfg = getattr(EnvConfig, train_cfg.preset)(seasons=C.TRAINING_SEASONS, deice_mode=train_cfg.mode) # make an env config from the preset
    collector = RolloutCollector(env_cfg, mappo_cfg, run_id, label) # set up collector

    # Setup network and agent
    network = ActorCriticNetwork(collector.obs_size, collector.state_size, collector.n_actions,
                                 mappo_cfg.hidden_sizes)
    agent = MAPPO(network, mappo_cfg, train_cfg.device)

    # Write down what this run is, so eval can rbuilt it later
    with open(run_dir / "run.json", "w", encoding="utf-8") as f:
        json.dump({"preset": train_cfg.preset, "mode": train_cfg.mode, "seed": seed,
                   "label": label, "train_run_id": run_id}, f, indent=4) # pretty printing https://docs.python.org/3/library/json.html

    history = {"update_step": [], "critic_loss": [], "actor_loss": [], "entropy": [],
               "approx_KL": [], "clip_fraction": [], "active_share": [],
               "episode_reward": [], "departed_rate": []}

    print(f"Training {label} on {train_cfg.preset} ({train_cfg.mode}): {env_cfg.describe()}")
    start = time.time()
    iteration = 0
    while collector.global_step < mappo_cfg.total_steps:
        rows = collector.collect(agent, iteration)                               # Collect one episode per copy
        for row in rows:
            append_row(row, C.TRAIN_RESULTS_PATH)                                # Append rows

        buffer = collector.buffer
        buffer.compute_advantages(mappo_cfg.gamma, mappo_cfg.gae_lambda)         # GAE once per batch
        active_share = float((buffer.masks.sum(-1) > 1).mean())                  # Share of crew rows with a real choice (more than 1 valid action)
        stats = agent.update(buffer)                                             # PPO epochs
        iteration += 1

        history["update_step"].append(collector.global_step)
        for key, value in stats.items():
            history[key].append(value)
        history["active_share"].append(active_share)
        history["episode_reward"].append(float(np.mean([r["return_total"] for r in rows]))) # Means bc multiple steps and envs
        history["departed_rate"].append(float(np.mean([r["departed_rate"] for r in rows]))) # Means bc multiple steps and envs

        if iteration % train_cfg.progress_print == 0:
            print(f"update {iteration} | step {collector.global_step} | episodes {collector.episodes_done} | "
                  f"reward {history['episode_reward'][-1]:.3f} | departed {history['departed_rate'][-1]:.3f} | "
                  f"KL {stats['approx_KL']:.3f} | clip {stats['clip_fraction']:.3f} | "
                  f"active {active_share:.3f} | {time.time() - start:.3f}s", flush=True)

        if train_cfg.checkpoint_every != -1 and iteration % train_cfg.checkpoint_every == 0: # Save checkpoint
            agent.save_checkpoint(run_dir / f"checkpoint_{collector.global_step}.pt")

    # The FINAL policy is the one evaluated
    agent.save_checkpoint(run_dir / "final.pt")
    history["train_time"] = time.time() - start
    history["total_steps"] = collector.global_step
    with open(run_dir / "history.pkl", "wb") as f:
        pickle.dump(history, f)
    print(f"Done: {collector.global_step} steps in {history['train_time']:.0f}s -> {run_dir}")
    return history


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", default="storms")
    parser.add_argument("--mode", default="gate", choices=["gate", "pad"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--n_envs", type=int, default=None)
    args = parser.parse_args()

    mappo_cfg = MAPPOConfig(seed=args.seed)
    if args.steps is not None:
        mappo_cfg = replace(mappo_cfg, total_steps=args.steps)
    if args.n_envs is not None:
        mappo_cfg = replace(mappo_cfg, n_envs=args.n_envs)

    train(TrainConfig(preset=args.preset, mode=args.mode), mappo_cfg)