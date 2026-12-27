import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "agents"))
sys.path.insert(0, str(ROOT / "envs"))

import constants as C
import analysis as A
from graphs import load_results, select_runs, load_training, generate_plots, plot_mode_comparison

names = ["simple", "storms", "full"]
modes = ["gate", "pad"]

if __name__ == "__main__":
    train_ = load_training()
    eval_ = load_results()

    # Policies compared WITHIN one preset and mode
    for name in names:
        for mode in modes:
            prefix = f"{name}_{mode}_"
            cfg_eval = eval_[eval_["run_id"].astype(str).str.startswith(prefix)]
            if cfg_eval.empty:
                continue
            print(f"{prefix}:")

            runs = {} #dict for the runs
            for agent in cfg_eval["agent"].unique():
                agent_rows = cfg_eval[cfg_eval["agent"] == agent]
                runs[agent] = agent_rows["run_id"].iloc[-1] #last id from each row

            selected = select_runs(cfg_eval, runs=runs) #keep runs of same setting

            cfg_train = None
            if train_ is not None:
                cfg_train_all = train_[train_["run_id"].astype(str).str.startswith(prefix)]
                latest_train = []
                for agent in cfg_train_all["agent"].unique():
                    agent_rows = cfg_train_all[cfg_train_all["agent"] == agent]
                    latest_train.append(agent_rows["run_id"].iloc[-1])
                cfg_train = cfg_train_all[cfg_train_all["run_id"].isin(latest_train)]
            generate_plots(selected, cfg_train, out_dir=C.RESULTS_DIR / "plots" / f"{name}_{mode}")

    # Gate vs pad, across modes + plus the sweep
    sweep = A.latest_runs(A.load(C.SWEEP_RESULTS_PATH)) if C.SWEEP_RESULTS_PATH.exists() else None
    plot_mode_comparison(A.latest_runs(A.load(C.EVAL_RESULTS_PATH)), sweep)