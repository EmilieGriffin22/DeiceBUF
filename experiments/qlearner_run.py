import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "envs", ROOT / "agents"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import constants as C
from env_config import EnvConfig
from deice_env import DeiceBUF
from qlearning_policy import QLearningPolicy
import runner
from datetime import datetime

# Available environment configurations
simple_eval_config = EnvConfig.simple(seasons=C.EVAL_SEASON)
storms_eval_config = EnvConfig.storms(seasons=C.EVAL_SEASON)

if __name__ == "__main__":
    names = ["simple", "storms"]
    now_str = f"{datetime.now():%Y%m%d-%H%M%S}"
    configs_to_run = [simple_eval_config, storms_eval_config]
    run_ids = ["simple_qlearning_eval_" + now_str, "storms_qlearning_eval_" + now_str]
    agent_name = "Tabular Q-Learning"
    for i in range(len(configs_to_run)):
        QLearningPolicy.q_table_path = str(C.RESULTS_DIR / f"qtable_{names[i]}")
        runner.run_policy(QLearningPolicy, configs_to_run[i], episode_ids=[], out=C.EVAL_RESULTS_PATH, run_id=run_ids[i])
    #QLearningPolicy.q_table_path = C.RESULTS_DIR / "qtable_simple.pkl"
    #runner.run_policy(QLearningPolicy, simple_eval_config, episode_ids=[], out=C.EVAL_RESULTS_PATH, run_id="simple_qlearning_eval_" + now_str)