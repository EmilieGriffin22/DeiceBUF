# Wraps a trained MAPPO checkpoint as a policy for the runner.
# MAPPOPolicy(env), then select_action(agent_name, observation, state) -> int
#
# DECENTRALIZED: each crew picks its own action from its own observation
# and mask, using only the shared actor. The critic is never used here.
# SAMPLED by default, not greedy: PPO optimizes the stochastic policy, and the argmax is
# biased toward WAIT here.

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "envs", ROOT / "agents"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import torch
import constants as C
from mappo import MAPPO


class MAPPOPolicy:
    checkpoint_path = None   # Set before constructing

    def __init__(self, env, device="cpu", greedy=False):
        self.env = env
        self.agent = MAPPO.from_checkpoint(self.checkpoint_path, device)
        self.greedy = greedy                                  # True = old argmax behaviour
        self.generator = torch.Generator(device=device)       # Own random stream for sampling

    # Call before each episode: same episode -> same random draws
    def reseed(self, seed):
        self.generator.manual_seed(int(seed))

    def select_action(self, agent_name, observation, state):
        if agent_name == C.RAMP:          # The ramp is a fixed rule, not a learner
            return C.NOOP_ACTION

        mask = self.env.action_mask(agent_name)   # Same mask the env sent in infos this tick
        if self.greedy:
            # act_greedy takes a batch of crew rows; here batch is just this one crew
            return int(self.agent.act_greedy(observation[None], mask[None])[0])

        obs = torch.as_tensor(observation[None], dtype=torch.float32, device=self.agent.device)
        mask = torch.as_tensor(mask[None], dtype=torch.float32, device=self.agent.device)
        with torch.no_grad():
            probs = self.agent.network.policy(obs, mask).probs          # (1, n_actions), 0 on illegal actions
        return int(torch.multinomial(probs, 1, generator=self.generator)[0, 0])