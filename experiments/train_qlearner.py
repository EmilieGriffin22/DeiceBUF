import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "envs", ROOT / "agents"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import constants as C
from env_config import EnvConfig
from deice_env import DeiceBUF
from episode_recorder import EpisodeRecorder, append_row
from qlearning_policy import MaskedQAgent, valid_action
from tabularQ import QLearningAgent
from discretize_crew import discretize_crew
from state import CrewPhase
import numpy as np
from datetime import datetime

def train_episode(env: DeiceBUF, agents, episode_id: int,
                run_id: str | None = None) -> dict:
    seed = episode_id
    obs, _ = env.reset(seed=seed, options={"episode_id": episode_id})
    rec = EpisodeRecorder(agent= "QLearningPolicy", seed=seed, run_id=run_id)
    rec.start(env.state_, env.cfg)
    pending = {a: None for a in env.agents} 
    while env.agents:
        actions={}
        for a in env.agents:
            if a== C.RAMP: #(if ramp do nth)
                actions[a]= C.NOOP_ACTION
                continue
            
            crew_id = int(a.replace(C.CREW_PREFIX, "")) #find the crew agent
            crew = env.state_.crews[crew_id]

            if crew.phase != CrewPhase.IDLE: #(if busy do nth)
                actions[a]= C.NOOP_ACTION
                continue
            
            agent = agents[a]
            key = discretize_crew(obs[a])
            legal_list = valid_action(env, a)

            p = pending[a]
            if p is not None: #checking the prev decison
                agent.update(False, p["key"], p["action"], p["reward"], key, legal_list, p["k"])
            
            action = agent.select_valid(key, legal_list, greedy=False)
            actions[a] = action
            pending[a] = {"key": key, "action": action, "reward": 0.0, "k": 0}

        obs, rewards, *_ = env.step(actions)
        rec.tick(env.state_, rewards, env.last_reward_terms)

        #collect tick reward
        for a, p in pending.items():
            if p is not None:
                p["reward"] += (agents[a].gamma ** p["k"]) * rewards[a]
                p["k"] += 1
    
    for a, p in pending.items():
        if p is not None:   # no next state: the episode ended
            agents[a].update(True, p["key"], p["action"], p["reward"], None, None, p["k"])
    for agent in agents.values():                                   
        agent.decay_epsilon()
    finish =rec.finish(env.state_)
    return finish

# Available environment configurations
simple_train_config = EnvConfig.simple(seasons= C.TRAINING_SEASONS)
storms_train_config = EnvConfig.storms(seasons= C.TRAINING_SEASONS)

if __name__ == "__main__":
    names = ["simple", "storms"]
    episodes = 3000
    now_str = f"{datetime.now():%Y%m%d-%H%M%S}"
    
    configs_to_run = [simple_train_config, storms_train_config]
    run_ids = ["simple_qlearning_train_" + now_str, "storms_qlearning_train_" + now_str]
    agent_name = "Tabular Q-Learning"

    for i in range(len(configs_to_run)):
        env = DeiceBUF(configs_to_run[i])
        crews = [a for a in env.possible_agents if a != C.RAMP]
        agents ={}
        for a, b in enumerate(crews):
            agents[b]= MaskedQAgent(env, action_space_size=env.cfg.crew_action_n, alpha=0.1, gamma =0.99, max_epsilon= 1.0, min_epsilon= 0.05, num_episodes=episodes, seed= a)
        rng = np.random.default_rng(0)
        run_id = run_ids[i]

        for epi in range(episodes):
            episode_id=  int(rng.choice(env._episode_pool))
            row= train_episode(env, agents, episode_id, run_id)
            append_row(row, C.TRAIN_RESULTS_PATH) 
        
        for a in crews:
            agents[a].save_q_table(C.RESULTS_DIR / f"qtable_{names[i]}_{a}.pkl")
            print(names[i], a, len(agents[a].q_table)) #states visited

        #print(a, episode_id, round(row["return_total"], 1), round(QAgent.epsilon, 3))
        #QAgent.save_q_table(C.RESULTS_DIR / f"qtable_train_{names[i]}.pkl")
        #print(len(QAgent.q_table)) #states visited