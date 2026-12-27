import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "agents"))
sys.path.insert(0, str(ROOT / "envs"))

import constants as C
from deice_env import _travel, DeiceBUF
from env_config import EnvConfig
import numpy as np
from tabularQ import QLearningAgent
from discretize_crew import discretize_crew
from pettingzoo.utils.env import ParallelEnv
from state import CrewPhase


# Legal actions, from the env's own mask (the single source of truth).
def valid_action(env, agent_name):
    if agent_name == C.RAMP:
        return [C.NOOP_ACTION]  # Do nothing if its the ramp agent
    return np.flatnonzero(env.action_mask(agent_name)).tolist()

# Uses the same masking as everywhere else now for consistency
class MaskedQAgent(QLearningAgent):
    # Get the best action available to the agent, random on tie
    def best_valid(self, state, legal_actions):
        q_values = self.q_table[state]
        values = []
        for i in legal_actions:
            values.append(q_values[i])
        max_value = np.max(values)
        tied_indices = []
        for i in legal_actions:
            if (q_values[i] == max_value):
                tied_indices.append(i)
        return self.np_random.choice(tied_indices)

    def select_valid(self, state, legal_actions, greedy):
        # If always greedy (e.g. not training anymore)
        if greedy:
            return self.best_valid(state, legal_actions)
        # Choose the action to take based on the epsilon-weighted coin flip.
        else:
            val = self.np_random.random()
            if val <= self.epsilon:  # Random action is <= epsilon
                return self.np_random.choice(legal_actions)
            else:
                return self.best_valid(state, legal_actions)  # Greedy action otherwise

    def update(self, terminated, state, action, reward, next_state, legal_actions, k):
        current = self.q_table[state][action]
        target = reward
        if not terminated:
            gamma = self.gamma ** k
            target = reward + gamma * self.q_table[next_state][self.best_valid(next_state, legal_actions)] # Use updated valid check
        self.q_table[state][action] = current + self.alpha * (target - current)

class QLearningPolicy:
    q_table_path = None

    def __init__(self, env):
        self.env = env
        self.agents = {}
        for a in env.possible_agents:
            if a == C.RAMP:
                continue
            agent = MaskedQAgent(env, action_space_size=env.cfg.crew_action_n, alpha=0.1, gamma=0.99, max_epsilon=1.0,
                                 min_epsilon=0.05, num_episodes=100, seed=0)
            agent.load_q_table(f"{self.q_table_path}_{a}.pkl")
            self.agents[a] = agent

    def select_action(self, agent_name, observation, state):
        if agent_name == C.RAMP:  # (if ramp do nth)
            return C.NOOP_ACTION

        crew_id = int(agent_name.replace(C.CREW_PREFIX, ""))  # find the crew agent
        crew = state.crews[crew_id]

        if crew.phase != CrewPhase.IDLE:  # (if busy do nth)
            return C.NOOP_ACTION

        key = discretize_crew(observation)
        legal_actions = valid_action(self.env, agent_name)
        return int(self.agents[agent_name].best_valid(key, legal_actions))


# if __name__ == "__main__":
    # env_config = EnvConfig.simple(seasons=C.TRAINING_SEASONS)
    # env = DeiceBUF(env_config)
    # obs, _ = env.reset(seed=42)
    # QAgent = MaskedQAgent(env, action_space_size=env.cfg.crew_action_n, alpha=0.1, gamma=0.99, max_epsilon=1.0,
    #                       min_epsilon=0.05, num_episodes=100, seed=0)
    # for agent_name in env.agents:
    #     key = discretize_crew(obs[agent_name])
    #     legal_list = valid_action(env, agent_name)
    #     print(QAgent.select_valid(key, legal_list, greedy=True))
    #     print(QAgent.select_valid(key, legal_list, greedy=False))
    #     print(agent_name, valid_action(env, agent_name))
    # QAgent.update(True, "A", 2, -10, None, None, 5)
    # print(QAgent.q_table["A"][2])
    # QAgent.update(True, "A", 2, -10, None, None, 5)
    # print(QAgent.q_table["A"][2])