import pickle
import math
import numpy as np
import collections
# A Q-learning based agent class
class QLearningAgent:
    # Used for q-table to keep size manageable; allows q-table to grow only as keys are inserted using a default dic
    def zero_action_values(self):
        return np.zeros(self.action_space_size)

    def __init__(self, env, action_space_size, alpha, gamma, max_epsilon, min_epsilon, num_episodes, seed=None):
        # Set parameters
        self.alpha = alpha
        self.gamma = gamma
        self.max_epsilon = max_epsilon
        self.min_epsilon = min_epsilon
        self.max_episodes = num_episodes
        self.np_random = np.random.RandomState(seed=seed)
        self.action_space_size = action_space_size

        # Create an empty q table for the environment.
        self.q_table = collections.defaultdict(self.zero_action_values)

        # Start epsilon at its maximum value
        self.epsilon = max_epsilon
        self.decay_factor = math.pow((self.min_epsilon / self.max_epsilon),(1/self.max_episodes)) # Exponential decay: reaches min_epsilon after max_episodes

    # Returns the index of the best action for the agent in the provided state
    # If multiple indices have the same best value, chooses randomly among them
    def best_action(self, state):
        q_values = self.q_table[state]
        max_value = np.max(q_values)
        tied_indices = np.where(q_values == max_value)[0]
        return self.np_random.choice(tied_indices)

    # Returns a random action index for the agent in the provided state
    def random_action(self, state):
        return self.np_random.randint(self.action_space_size)

    # Select an action to take in the current state based on the Q-Table
    def select_action(self, state, greedy):
        # If always greedy (e.g. not training anymore)
        if greedy:
            return self.best_action(state)
        # Choose the action to take based on the epsilon-weighted coin flip.
        else:
            val = self.np_random.random()
            if val <= self.epsilon: # Random action is <= epsilon
                return self.random_action(state)
            else:
                return self.best_action(state) # Greedy action otherwise

    def get_q_table(self):
        return self.q_table

    # Q-table access for debugging later; returns current values of actions in S=state
    def get_q_values(self, state):
        return self.q_table[state]

    # Epsilon access for creating a decay graph
    def get_epsilon(self):
        return self.epsilon

    # Returns the value used to update the table based on the Q-Learning algorithm
    # Chooses the action for which the expected discounted, cumulative, future reward is the highest
    def value_for_update(self, next_state):
        return self.q_table[next_state][self.best_action(next_state)]

    # Decay epsilon exponentially (rate set in __init__)
    # Decay factor = (Final epsilon value / Initial epsilon value)^(1/number of episodes)
    def decay_epsilon(self):
        self.epsilon = max(self.min_epsilon, self.epsilon * self.decay_factor)

    # Perform the Q(S, A) update using the formula in S&B
    def update_q_table(self, terminated, state, action, reward, next_state):
        current = self.q_table[state][action]
        target = reward
        if not terminated:
            target = reward + self.gamma * self.value_for_update(next_state)
        self.q_table[state][action] = current + self.alpha * (target - current)

    # Pretty print the Q-Table
    def print_q_table(self, precision, columns):
        q_tab_sort = sorted(self.q_table.keys())

        fmt = f"{{:.{precision}f}}"
        np.set_printoptions(formatter={'float_kind': fmt.format})

        # Pre make key:value pairs so all can be printed at the same length
        entries = []
        for state in q_tab_sort:
            key_str = str(state)
            val_str = str(self.q_table[state])
            entries.append(f"{key_str} : {val_str}")

        # Find the widest entry so every column lines up
        col_width = max(len(e) for e in entries) + 2

        for i, entry in enumerate(entries):
            print(entry.ljust(col_width), end="")
            if (i + 1) % columns == 0:
                print()
        print()

    # Save the Q-table in a .pkl file
    def save_q_table(self, filename):
        with open(filename, 'wb') as f:
            pickle.dump(self.q_table, f)
        f.close()

    # Load the q-table from the pkl file.
    def load_q_table(self, filename):
        with open(filename, 'rb') as f:
            self.q_table = pickle.load(f)
        f.close()

# Runs episode for the parameter agent in the parameter environment.
# If learning = False, do not update Q-table (used to test trained agent), otherwise update Q-table based on the agent's observations
# If render = False, do not create images for this episode. Otherwise, do.
# Returns the total reward earned in the episode
# Uses the seed parameter to set the seed for the environment; default None is un-reproducible randomness.
def run_episode(environment, agent, max_timesteps=-1, seed=None, render=False, learning=False):
    state, info = environment.reset(max_timesteps=max_timesteps, seed=seed)
    done = False
    greedy = not learning # Choose greedy all the time if not learning anymore
    reward_total = 0
    while not done:
        action = agent.select_action(state, greedy)
        observation, reward, terminated, truncated, info = environment.step(action)
        reward_total += reward
        if render:
            environment.render()
        if learning:
            agent.update_q_table(terminated, state, action, reward, observation)
        state = observation
        done = truncated or terminated
    return reward_total

# Trains the parameter agent in the parameter environment for max_episodes
# Returns a dictionary mapping episode: total_reward_earned
# Returns another dictionary mapping episode: epsilon_used
# Trains the agent in an UN-seeded (random) environment.
def train_agent(environment, agent, num_episodes:int, max_timesteps=256):
    total_rewards = {}
    epsilon_used = {}
    for episode in range(num_episodes):
        epsilon_used[episode] = agent.get_epsilon() # Agent class handles epsilon decay as seen below
        episode_reward = run_episode(environment, agent, seed=None, max_timesteps=max_timesteps, render=False, learning=True)
        agent.decay_epsilon()
        total_rewards[episode] = episode_reward
    return total_rewards, epsilon_used