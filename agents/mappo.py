from dataclasses import dataclass, asdict
import torch
import torch.nn as nn
from torch.distributions import Categorical, Normal
import numpy as np
from typing import NamedTuple

from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "envs"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import constants as C

# Hyperparameters dataclass
@dataclass(frozen=True)
class MAPPOConfig:
    n_envs: int = 16                # E
    rollout_len: int = 360          # T: one full episode per env copy
    gamma: float = 0.995
    gae_lambda: float = 0.95   # Typical Value
    value_clip: float = 0.2
    policy_clip: float = 0.2    # Typical Value
    epochs: int = 4                 # K passes over each batch
    minibatch_ticks: int = 720      # Ticks per minibatch (x n_crews actor rows)
    actor_lr: float = 3e-4
    critic_lr: float = 1e-3
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5
    reward_scale: float = 0.01  # Rewards divided by ~100
    hidden_sizes: tuple[int, ...] = (256, 256)
    total_steps: int = 2_000_000    # Env ticks summed over copies
    seed: int | None = None

    def __post_init__(self):
        if self.n_envs * self.rollout_len % self.minibatch_ticks != 0:
            raise ValueError(f"n_envs {self.n_envs} * rollout_len {self.rollout_len} must be divisible by {self.minibatch_ticks}")

# Helper method to make class-creation simpler.
# DeBUF doesn't have image observations, so no CNN is needed.
# Use linear hidden layers determined by the parameter.
def make_body(in_size, hidden=(256, 256)):
    layers = []
    for h in hidden:
        layers += [nn.Linear(in_size, h), nn.ReLU()] # ReLU after each hidden layer
        in_size = h
    return nn.Sequential(*layers), in_size

class ActorCriticNetwork(nn.Module):
    def __init__(self, obs_size, state_size, n_actions, hidden=(256, 256)):
        super().__init__()
        self.actor_body, n = make_body(obs_size, hidden)     # 35 floats into hidden layers
        self.actor_head = nn.Linear(n, n_actions)            # Out from hidden -> 12 logits for actions

        critic_body, m = make_body(state_size, hidden)       # 119 floats for critic obs -> hidden
        self.critic = nn.Sequential(critic_body, nn.Linear(m, 1))   # One input, can use sequential

        # Store sizes
        self.sizes = {"obs_size": obs_size, "state_size": state_size,
                      "n_actions": n_actions, "hidden": tuple(hidden)}

    # One row per crew: Obs (Batch, 35), mask (Batch, 12) -> distribution over that crew's LEGAL actions
    def policy(self, obs, mask):
        logits = self.actor_head(self.actor_body(obs))
        logits = logits.masked_fill(mask == 0, -1e9)          # Illegal actions get ~0 probability
        return Categorical(logits=logits)

    # State (B, 119) -> V(s), one per tick
    def value(self, state):
        return self.critic(state).squeeze(-1)

class Batch(NamedTuple):
    obs: torch.Tensor          # (TxE, n_crews, Crews Obs Len)
    mask: torch.Tensor         # (TxE, n_crews, n_actions)
    actions: torch.Tensor      # (TxE, n_crews) long
    old_logp: torch.Tensor     # (TxE, n_crews)
    active: torch.Tensor       # (TxE, n_crews) bool
    state: torch.Tensor        # (TxE, 119)
    values: torch.Tensor       # (TxE,)
    advantages: torch.Tensor   # (TxE,)
    returns: torch.Tensor      # (TxE,)

# Takes inputs with shape (T,) and computes GAE returns
# This is the critic target, and MAPPO has one, centralized critic
# DeBUF never truncates, only terminates so just need dones
def GAE(rewards, lambd, dones, values, gamma):
    T = len(rewards) # Length of input
    advantages = np.zeros(T, dtype=np.float32)
    last = 0.0
    for t in reversed(range(T)): # Loop backwards from end
        next_value = 0.0 if t == T - 1 else values[t+1] # If no next value, 0
        non_terminal = 1 - dones[t]  # 0 if terminal, 1 if not
        delta = rewards[t] + gamma * next_value * non_terminal - values[t]
        last = delta + gamma * lambd * non_terminal * last
        advantages[t] = last
    returns = advantages + values
    return advantages, returns

class RolloutBuffer:
    # T -> Number of steps in a batch
    # E -> Number of envs running in parallel
    # n_crews -> Number of crew agents
    # crew_obs_size -> Elements in crew observation (single), 35
    # n_actions -> Number of actions available to crew, depends on config
    # state_size -> Number of elements in critic state, 119
    def __init__(self, T, E, n_crews, crew_obs_size, n_actions, state_size):
        self.T = T
        self.E = E
        self.n_crews = n_crews
        self.crew_obs_size = crew_obs_size
        self.n_actions = n_actions
        self.state_size = state_size

        # Initialize
        self.observations = np.zeros(shape=(self.T, self.E, self.n_crews, self.crew_obs_size), dtype=np.float32)
        self.masks = np.zeros(shape=(self.T, self.E, self.n_crews, self.n_actions), dtype=np.float32)
        self.actions = np.zeros(shape=(self.T, self.E, self.n_crews), dtype=np.int64)
        self.old_logprobs = np.zeros(shape=(self.T, self.E, self.n_crews), dtype=np.float32)
        self.states = np.zeros(shape=(self.T, self.E, self.state_size), dtype=np.float32)
        self.rewards = np.zeros(shape=(self.T, self.E), dtype=np.float32)
        self.values = np.zeros(shape=(self.T, self.E), dtype=np.float32)
        self.dones = np.zeros(shape=(self.T, self.E), dtype=np.float32)

        # Placeholders
        self.advantages = None
        self.returns = None

    def add(self, t, obs, mask, action, old_logp, state, value, reward, done):
        # Reset
        if t == 0:
            self.advantages = self.returns = None

        self.observations[t] = obs
        self.masks[t] = mask
        self.actions[t] = action
        self.old_logprobs[t] = old_logp
        self.states[t] = state
        self.values[t] = value
        self.rewards[t] = reward
        self.dones[t] = done

    def to_tensors(self, device):
        assert self.advantages is not None and self.returns is not None, "Must call compute_advantages before to_tensors"

        flat_obs = self.observations.reshape(self.T * self.E, self.n_crews, self.crew_obs_size)
        flat_mask = self.masks.reshape(self.T * self.E, self.n_crews, self.n_actions)
        flat_state = self.states.reshape(self.T * self.E, self.state_size)
        flat_actions = self.actions.reshape(self.T * self.E, self.n_crews)
        flat_logprobs = self.old_logprobs.reshape(self.T * self.E, self.n_crews)
        flat_values = self.values.reshape(self.T * self.E)
        flat_advantages = self.advantages.reshape(self.T * self.E)
        flat_returns = self.returns.reshape(self.T * self.E)

        obs = torch.as_tensor(flat_obs, dtype=torch.float32, device=device)
        mask = torch.as_tensor(flat_mask, dtype=torch.float32, device=device)
        state = torch.as_tensor(flat_state, dtype=torch.float32, device=device)
        actions = torch.as_tensor(flat_actions, dtype=torch.int64, device=device)
        logprobs = torch.as_tensor(flat_logprobs, dtype=torch.float32, device=device)
        values = torch.as_tensor(flat_values, dtype=torch.float32, device=device)
        advantages = torch.as_tensor(flat_advantages, dtype=torch.float32, device=device)
        returns = torch.as_tensor(flat_returns, dtype=torch.float32, device=device)

        active = mask.sum(-1) > 1  # (T·E, n_crews) bool: does this crew have an actual choice this tick?

        batch = Batch(obs=obs, mask=mask, actions=actions, old_logp=logprobs, active=active, state=state,
                      values=values, advantages=advantages, returns=returns)

        return batch

    def compute_advantages(self, gamma, lambd):
        self.advantages = np.zeros((self.T, self.E), dtype=np.float32) # T steps x E env copies
        self.returns = np.zeros((self.T, self.E), dtype=np.float32) # T steps x E env copies

        # Run for each env copy separately
        for e in range(self.E):
            self.advantages[:, e], self.returns[:, e] = GAE(self.rewards[:, e], lambd, self.dones[:, e],
                                                            self.values[:, e], gamma)


class MAPPO:
    # Initialize MAPPO
    def __init__(self, network, config, device):
        self.config = config
        self.device = device

        # Move to GPU
        self.network = network.to(device)

        # Combine actor portion params
        actor_params = list(self.network.actor_body.parameters()) + list(self.network.actor_head.parameters())
        self.actor_optimizer = torch.optim.Adam(actor_params, lr=self.config.actor_lr)  # Separate networks -> Separate Optimizers
        self.critic_optimizer = torch.optim.Adam(self.network.critic.parameters(), lr=self.config.critic_lr)

    # Input: obs (E, n_crews, obs_size), mask (E, n_crews, n_actions), state (E, state_size) --> Right from DeiceBUF
    # Output: actions (E, n_crews), log_probs (E, n_crews), values (E,), as numpy arrays
    def act(self, obs, mask, state):
        E = obs.shape[0]
        n_crews = obs.shape[1]
        obs_size = obs.shape[2]
        n_actions = mask.shape[2]

        obs = torch.as_tensor(obs, dtype=torch.float32, device=self.device).reshape(E * n_crews, obs_size)
        mask = torch.as_tensor(mask, dtype=torch.float32, device=self.device).reshape(E * n_crews, n_actions)
        state = torch.as_tensor(state, dtype=torch.float32, device=self.device)

        with torch.no_grad():
            policy = self.network.policy(obs, mask) # Handles masking
            values = self.network.value(state)
            actions = policy.sample()
            log_probs = policy.log_prob(actions)

            actions = actions.reshape(E, n_crews)
            log_probs = log_probs.reshape(E, n_crews)

            return actions.cpu().numpy(), log_probs.cpu().numpy(), values.cpu().numpy()

    # Input: One envs obs (n_crews, obs_size), mask (n_crews, n_actions) --> Right from DeiceBUF
    # Output: actions (n_crews,) -- the masked argmax
    def act_greedy(self, obs, mask):
        obs = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        mask = torch.as_tensor(mask, dtype=torch.float32, device=self.device)

        with torch.no_grad():
            policy = self.network.policy(obs, mask)  # Handles masking
            actions = policy.probs.argmax(-1)
            return actions.cpu().numpy()

    # Perform an update of the actor and critic networks based on the buffer contents
    def update(self, buffer) -> dict:
        stats = {
            "critic_loss": [],
            "actor_loss": [],
            "entropy": [],
            "approx_KL" : [],
            "clip_fraction" : [],
        }

        batch = buffer.to_tensors(device=self.device)       # Once per batch, outside the loops
        n = batch.state.shape[0]                            # TxE ticks

        # Normalize advantages
        rows = batch.advantages[:, None].expand(-1, batch.obs.shape[1])[batch.active]
        batch = batch._replace(advantages=(batch.advantages - rows.mean()) / (rows.std() + 1e-5))

        # K epochs over the same batch for PPO
        for epoch in range(self.config.epochs):
            # Make chosen minibatches randomized
            perm = torch.randperm(n, device=self.device)

            # For a minibatch of size M = config.minibatch_ticks
            for start in range(0, n, self.config.minibatch_ticks):
                idx = perm[start:start + self.config.minibatch_ticks] # The indexes covered in the minibatch

                # Critic
                new_v = self.network.value(batch.state[idx])        # New params, with gradients
                old_v = batch.values[idx]                           # Stored at collection, fixed
                ret = batch.returns[idx]                            # GAE targets, fixed

                # Value clipping
                v_clipped = old_v + torch.clamp(new_v - old_v, -self.config.value_clip, self.config.value_clip)
                critic_loss = torch.max((new_v - ret).pow(2), (v_clipped - ret).pow(2)).mean() # Take the LARGER loss as pessimistic for the critic
                stats["critic_loss"].append(critic_loss.item())

                self.critic_optimizer.zero_grad()
                critic_loss.backward()
                nn.utils.clip_grad_norm_(self.network.critic.parameters(), self.config.max_grad_norm)
                self.critic_optimizer.step()

                # Actor Update
                # (1) Reshaping
                n_crews = batch.obs.shape[1]  # (T·E, n_crews, obs_size)
                obs_size = batch.obs.shape[2]
                n_actions = batch.mask.shape[2]  # (T·E, n_crews, n_actions)
                M = len(idx) # Minibatch size

                reshaped_obs = batch.obs[idx].reshape(M * n_crews, obs_size)
                reshaped_mask = batch.mask[idx].reshape(M * n_crews, n_actions)
                reshaped_action = batch.actions[idx].reshape(M * n_crews,)
                reshaped_old_logp = batch.old_logp[idx].reshape(M * n_crews,)
                reshaped_active = batch.active[idx].reshape(M * n_crews,)
                reshaped_advantages = batch.advantages[idx][:, None].expand(M, n_crews).reshape(M * n_crews)

                if reshaped_active.any():
                    # (2) New policy values
                    new_policy = self.network.policy(reshaped_obs, reshaped_mask) # (M x n_crews, Categoricals)
                    new_logp = new_policy.log_prob(reshaped_action)
                    assert new_logp.shape == reshaped_old_logp.shape == reshaped_advantages.shape == reshaped_active.shape # Shape check

                    ratio = torch.exp(new_logp - reshaped_old_logp)
                    with torch.no_grad():
                        stats["approx_KL"].append((reshaped_old_logp - new_logp)[reshaped_active].mean().item())
                        clip_fraction = ((ratio - 1).abs() > self.config.policy_clip)[reshaped_active].float().mean()
                        stats["clip_fraction"].append(clip_fraction.item())

                    surr1 = ratio * reshaped_advantages
                    surr2 = ratio.clamp(1 - self.config.policy_clip, 1 + self.config.policy_clip) * reshaped_advantages

                    entropy = new_policy.entropy()[reshaped_active].mean()
                    stats["entropy"].append(entropy.item())
                    actor_loss = -torch.min(surr1, surr2)[reshaped_active].mean() - self.config.entropy_coef * entropy
                    stats["actor_loss"].append(actor_loss.item())

                    # (3) Backward pass
                    self.actor_optimizer.zero_grad()
                    actor_loss.backward()
                    actor_params = list(self.network.actor_body.parameters()) + list(self.network.actor_head.parameters())
                    nn.utils.clip_grad_norm_(actor_params, self.config.max_grad_norm)
                    self.actor_optimizer.step()

        for s in stats.keys():
            stats[s] = np.mean(stats[s])

        return stats

    # Save the network, optimizer states, and config
    def save_checkpoint(self, file_path):
        checkpoint = {
            'network': self.network.state_dict(),
            'actor_optimizer': self.actor_optimizer.state_dict(),
            'critic_optimizer': self.critic_optimizer.state_dict(),
            'config': asdict(self.config),
            'sizes': self.network.sizes
        }

        torch.save(checkpoint, file_path)

    # Load the network, optimizer states, and config into an already set-up agent
    def load_checkpoint(self, file_path):
        checkpoint = torch.load(file_path, map_location=self.device)
        self.network.load_state_dict(checkpoint['network'])
        self.actor_optimizer.load_state_dict(checkpoint['actor_optimizer'])
        self.critic_optimizer.load_state_dict(checkpoint['critic_optimizer'])
        self.config = MAPPOConfig(**checkpoint['config'])

    # Build an agent from a saved file
    @classmethod
    def from_checkpoint(cls, file_path, device):
        ck = torch.load(file_path, map_location=device)
        config = MAPPOConfig(**ck["config"])
        network = ActorCriticNetwork(**ck["sizes"])
        agent = cls(network, config, device)
        agent.network.load_state_dict(ck["network"])
        agent.actor_optimizer.load_state_dict(ck["actor_optimizer"])
        agent.critic_optimizer.load_state_dict(ck["critic_optimizer"])
        return agent