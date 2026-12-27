# First-Come, First-Served (FCFS) heuristic policy for DeiceBUF.
# BEHAVIOR
#   Greedy baseline that prioritizes aircraft strictly by their ready time.
#   Selects the waiting job that became ready earliest.
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "envs"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import constants as C
from state import JobStatus
from regime_rule import choose_regime
import numpy as np
class FCFSPolicy:
    def __init__(self, env):
        self.env = env
        assert self.env.cfg.ramp_is_agent == False, "FCFS only works with crew agents"

    def select_action(self, agent_name: str, observation: np.ndarray, state) -> int:
        if agent_name == C.RAMP:
            return C.NOOP_ACTION  # Do nothing
        # Find our crew object to check tank levels
        crew_id = int(agent_name.replace(C.CREW_PREFIX, ""))  # Find the crew agent
        crew = state.crews[crew_id]  # find them in the environment
        waiting_jobs = [(job_idx, job) for job_idx, job in enumerate(state.jobs) if
                        job.status == JobStatus.AWAITING_DEICE]  # filter if they are waiting to be deiced
        if not waiting_jobs:
            return C.NOOP_ACTION  # if not do nothing
        waiting_jobs.sort(key=lambda item: (item[1].ready_at, item[
            1].id))  # sort by ready time, first come first serve (job id breaks ties)
        target_job_id, target_job = waiting_jobs[0]  # set priority to first arrival
        regime = choose_regime(self.env, state, target_job)  # Type I if its holdover covers taxi + queue, else I+IV --> New rule
        if self.env.cfg.enable_refill:  # check if we have enough fuel
            req_i = C.GAL_I[target_job.size]
            req_iv = C.GAL_IV[target_job.size] if regime == C.REGIME_TYPE_I_IV else 0.0
            if crew.tank_i < req_i or crew.tank_iv < req_iv:
                return C.CREW_REFILL_ACTION  # If not refill
        pool = self.env._action_pools.get(agent_name, [])  # action pool mapping
        if target_job_id in pool:
            if not self.env._can_spray(state, crew, target_job, regime):  # e.g. heavy snow: nothing is legal
                return C.NOOP_ACTION
            slot_idx = pool.index(target_job_id)
            return 2 + (
                        slot_idx * self.env.cfg.n_regimes) + regime  # do the environment action indexing formula: 2 + (slot * n_regimes) + regime
        return C.NOOP_ACTION