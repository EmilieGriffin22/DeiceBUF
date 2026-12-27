# Shortest Slack Time First (SSTF) heuristic policy for DeiceBUF.
# BEHAVIOR
#  Serves the aircraft in this crew's pool with the least slack: sched_dep - (t + travel + spray time).
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "envs"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import constants as C
from state import JobStatus
from observations import travel_ticks # travel time (gate) or bay setup (pad) for the slack formula
from regime_rule import choose_regime, spray_ticks
import numpy as np

class SSTFPolicy:
    def __init__(self, env):
        self.env = env
        assert self.env.cfg.ramp_is_agent == False, "SSTFPolicy only works with crew agents"
    def select_action(self, agent_name: str, observation: np.ndarray, state) -> int:
        if agent_name == C.RAMP:
            return C.NOOP_ACTION  # Do nothing if its the ramp agent
        crew_id = int(agent_name.replace(C.CREW_PREFIX, "")) #find crew agent
        crew = state.crews[crew_id] #find them in the environment
        pool = self.env._action_pools.get(agent_name, []) #action pool mapping
        # Rank only the aircraft in this crew's pool: the ones it can see and act on.
        waiting_jobs = [(job_idx, state.jobs[job_idx]) for job_idx in pool if state.jobs[job_idx].status == JobStatus.AWAITING_DEICE] #filter if they are waiting to be deiced
        if not waiting_jobs:
            return C.NOOP_ACTION

        def compute_operational_slack(job):
            travel_time = int(travel_ticks(state, crew.at_gate, job.gate)) #travel time for the crew
            spray_time = spray_ticks(job, choose_regime(self.env, state, job)) #spray time for the fluid this job would actually get
            slack = job.sched_dep - (state.t + travel_time + spray_time) #operational slack = sched_dep - (t + travel + spray_time)
            return (slack, job.id) #return the slack
        waiting_jobs.sort(key=lambda item: compute_operational_slack(item[1])) #sort by tightest slack
        target_job_id, target_job = waiting_jobs[0] #set the priority to the tightest slack
        regime = choose_regime(self.env, state, target_job) # Type I if its holdover covers taxi + queue, else I+IV --> New rule
        if self.env.cfg.enable_refill: #check for refill
            req_i = C.GAL_I[target_job.size]
            req_iv = C.GAL_IV[target_job.size] if regime == C.REGIME_TYPE_I_IV else 0.0
            if crew.tank_i < req_i or crew.tank_iv < req_iv: #if empty then do a refill
                return C.CREW_REFILL_ACTION
        if target_job_id in pool:
            if not self.env._can_spray(state, crew, target_job, regime): # e.g. heavy snow: nothing is legal
                return C.NOOP_ACTION
            slot_idx = pool.index(target_job_id)
            return 2 + (slot_idx * self.env.cfg.n_regimes) + regime#do the environment action indexing formula: 2 + (slot * n_regimes) + regime
        return C.NOOP_ACTION