# DeiceBUF -- gate de-icing at BUF as a PettingZoo ParallelEnv.
# Agents: Ramp = releases treated aircraft to push back, crew_i    drives to an aircraft and sprays it, or goes to the depot.

# ***** Flow *****
#   At time t an agent selects an action based on its observation. The results of the combined actions
#   of all agents are then applied to t to create the state t + 1 which the agents observe.
#
#   1) Apply Actions --> Crews = Pick job or head to depot. Ramp releases a treated aircraft if one exists.
#   2) Increment time
#   3) Change BOARDING jobs to AWAITING_DEICE if now t >= ready_at
#   4) Crew Timers: Identify needs to transition travel -> spray, spray -> treated, refill done, back in service
#      based on the new time that it now is.
#   5) Taxi Timers: Determine which planes can transition from PUSHED -> IN QUEUE based on taxii time.
#   6) Runway: Let front of queue depart if slot is open.
#   7) Holdover: Tick everyone down. Anything that hits 0 --> AWAITING_DEICE and expiries++
#   8) If t is now end of episode, whatever is on ground == canceled

#   Pad mode
#   BOARDING --> READY_AT_GATE --> (ramp releases) TO_PAD --> AWAITING_DEICE (the pad queue, crew-visible)
#   --> IN_SERVICE --> PUSHED (pad --> runway leg; skips TREATED) --> IN_QUEUE --> DEPARTED.
#   Crews never leave the pad: they stay at DEPOT_GATE, which stands in for it.

#  CHOICE: An aircraft whose holdover expires on the same tick it reaches the front of the queue departs rather than expiring.

import sys
from pathlib import Path
import numpy as np
from gymnasium import spaces
from pettingzoo.utils.env import ParallelEnv
import functools
ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "data" / "flight_schedule", ROOT / "data" / "hot_table",
           ROOT / "data" / "travel_time"):
    sys.path.insert(0, str(_p))
import constants as C
import observations as OBS
import rewards as R
from state import Crew, CrewPhase, EnvState, Job, JobStatus
from env_config import EnvConfig
from typing import NamedTuple

class JobSnapshot(NamedTuple):
    status: JobStatus
    respray_count: int
    fluid_i: float
    fluid_iv: float

# Load data once per process for efficiency
@functools.lru_cache(maxsize=1)
def _tables():
    import pandas as pd
    flights = pd.read_parquet(C.FLIGHT_TABLE_PATH)
    episodes = pd.read_parquet(C.EPISODE_INDEX_PATH)
    weather = pd.read_csv(C.WEATHER_TABLE_PATH)

    # Just triple-check that everything is a normalized date time (normalize --> midnight).
    weather["_day"] = pd.to_datetime(weather["date"]).dt.normalize()
    weather["_hour"] = pd.to_datetime(weather["date"]).dt.hour
    flights["_day"] = pd.to_datetime(flights["date"]).dt.normalize()
    episodes["_day"] = pd.to_datetime(episodes["date"]).dt.normalize()

    return flights, episodes, weather

# A per gate taxi FLOOR.
# Keyed by runway config: {cfg: {gate: ticks}}
@functools.lru_cache(maxsize=1)
def _taxi_tables() -> dict[str, dict[int, int]]:
    import pandas as pd
    import flightData as F

    buf = pd.read_parquet(C.BUF_FLIGHTS_PATH)
    buf_wx = F.attach_weather(buf, F.load_weather_table())
    raw = F.build_taxi_by_gate(buf_wx, C.CARRIER_GATES, C.GATE_INDEX, C.COMMON_USE)

    # Ticks are whole minutes everywhere else; keep it that way.
    table = {cfg: {g: int(round(v)) for g, v in gates.items()}
             for cfg, gates in raw.items()}

    missing = [cfg for cfg in C.RUNWAY_CFGS if cfg not in table]
    if missing:
        raise ValueError(f"taxi calibration has no entry for runway config(s) {missing}; ")
    return table

# Travel-time matrix
@functools.lru_cache(maxsize=1)
def _travel():
    return OBS._travel_matrix()[0]

# HOT-Table
@functools.lru_cache(maxsize=1)
def _hot_rows():
    import hot_table
    return hot_table.load_hot()

class DeiceBUF(ParallelEnv):
    metadata = {"render_modes": ["ansi", "human"]}

    # A subset of episode ids that can be used by reset()
    def _build_pool(self) -> np.ndarray:
        flights, episodes, _ = _tables()
        rows = episodes
        if self.cfg.seasons is not None:
            rows = rows[rows["season"].isin(self.cfg.seasons)]
        if self.cfg.episode_ids is not None:
            rows = rows[rows["episode_id"].isin(self.cfg.episode_ids)]
        if rows.empty:
            raise ValueError(f"No episodes match {self.cfg.seasons or self.cfg.episode_ids}")

        # The index promises at least N_JOBS_MIN flights per six-hour WINDOW,
        # but the drain means the last cfg.drain ticks of that window admit
        # nobody
        if self.cfg.drain > 0 and self.cfg.episode_ids is None:
            starts = np.sort(flights["abs_min"].to_numpy())
            keep = []
            for day, start_min in zip(rows["_day"], rows["start_min"]):
                lo = (day - C.EPOCH).days * C.MINUTES_PER_DAY + int(start_min)
                keep.append(int(np.searchsorted(starts, lo + self.cfg.arrival_window)
                                - np.searchsorted(starts, lo)) >= C.N_JOBS_MIN)
            rows = rows[np.array(keep, dtype=bool)]
            if rows.empty:
                raise ValueError(
                    f"drain={self.cfg.drain} leaves no episode with {C.N_JOBS_MIN} "
                    f"admitted flights; lower drain or rebuild index")
        return rows["episode_id"].to_numpy()

    # Load the weather trace for the episode in the selected row of episodes_index
    # Obey fixed_oat and fixed_intensity if configured
    # Six hourly records as a list of dict
    def _build_wx_trace(self, weather, row) -> list[dict]:
        hours = self.cfg.horizon // C.MINUTES_PER_HOUR
        if self.cfg.fixed_intensity is not None:
            oat = self.cfg.fixed_oat_f if self.cfg.fixed_oat_f is not None else 26.0 # Default of modal temp
            return [{"intensity": int(self.cfg.fixed_intensity), "oat_f": float(oat)}
                    for _ in range(hours)]

        start_h = int(row["start_min"]) // C.MINUTES_PER_HOUR
        day = row["_day"]

        # Load and sort weather records
        sub = weather[(weather["_day"] == day)
                      & (weather["_hour"] >= start_h)
                      & (weather["_hour"] < start_h + hours)].sort_values("_hour")

        # Couldn't find the correct number of weather records.
        if len(sub) != hours:
            raise ValueError(
                f"episode {int(row['episode_id'])} ({day.date()} +{row['start_min']} min) "
                f"resolves {len(sub)} of {hours} weather hours")

        # Build the trace itself
        trace = [{"intensity": int(r.intensity), "oat_f": float(r.oat_f)}
                 for r in sub.itertuples()]

        # If a fixed temp was set, update
        if self.cfg.fixed_oat_f is not None:
            trace = [dict(w, oat_f=float(self.cfg.fixed_oat_f)) for w in trace]
        return trace

    # Find the departures inside the episode's window
    def _build_jobs(self, flights, row) -> list[Job]:
        lo = (row["_day"] - C.EPOCH).days * C.MINUTES_PER_DAY + int(row["start_min"]) # NumDaysSinceJan2023xMinutesPerDay + StartMinAsTimeSinceMidnight = Abs Low
        hi = lo + self.cfg.arrival_window # End of the ARRIVAL window; the episode
                                          # keeps running for cfg.drain ticks past
                                          # this so these aircraft can finish.

        # Gather matching flights and sort by scheduled time
        sel = flights[(flights["abs_min"] >= lo) & (flights["abs_min"] < hi)] \
            .sort_values("abs_min")

        # Build the list of jobs
        jobs = []
        for i, f in enumerate(sel.itertuples()):
            sched = int(f.abs_min - lo)  # Relative to window start
            ready = int(max(0, f.ready_abs - lo)) # Relative to window start, can't be before 0 (ready immediately)
            jobs.append(Job(
                id=i,  # id MUST equal position
                gate=int(f.gate),
                size=int(f.size),
                sched_dep=sched,
                ready_at=min(ready, sched),
                has_downline=bool(f.has_downline),
                status=JobStatus.BOARDING if ready > 0 else self._ready_status(),
                needs_deice=self.cfg.require_deice_always,  # Automatically needs de-icing iff require_deice_always is on
            ))
        return jobs


    # Get the gymnasium.Box() observation space for the parameter agent.
    # Required by parallel env API
    @functools.lru_cache(maxsize=None)
    def observation_space(self, agent: str) -> spaces.Box:
        n = C.OBS_RAMP_LEN if agent == C.RAMP else C.OBS_CREW_LEN
        return spaces.Box(low=0.0, high=1.0, shape=(n,), dtype=np.float32) # Represents the Cartesian product of n closed intervals

    # Return observations dict based on state.
    # Where the slot -> aircraft binding is frozen.
    def _observations(self) -> dict[str, np.ndarray]:
        s = self.state_
        out = {C.RAMP: OBS.get_ramp_observation(s)}
        self._action_pools = {C.RAMP: [j.id for j in self._ramp_pool(s)]}
        for i in range(self.cfg.n_crews):
            out[f"{C.CREW_PREFIX}{i}"] = OBS.get_crew_observation(s, i)
            self._action_pools[f"{C.CREW_PREFIX}{i}"] = [
                j.id for j in self._crew_pool(s, s.crews[i])]
        # Masks come from the SAME frozen pools, so a legal slot is always the aircraft the agent saw.
        self._action_masks = self._build_masks(s)
        return {a: out[a] for a in self.agents} if self.agents else out

    # Legal actions for an agent, as of its latest observation (1 = legal).
    # Also returned every as infos[agent]["action_mask"].
    def action_mask(self, agent: str) -> np.ndarray:
        return self._action_masks[agent]

    def _build_masks(self, s: EnvState) -> dict[str, np.ndarray]:
        masks = {}
        if self.cfg.ramp_is_agent:
            m = np.zeros(self.cfg.ramp_action_n, dtype=np.int8)
            m[C.NOOP_ACTION] = 1
            m[1:1 + len(self._action_pools[C.RAMP])] = 1   # every treated aircraft it can see is valid, as is no-op
            masks[C.RAMP] = m
        for i, crew in enumerate(s.crews):
            name = f"{C.CREW_PREFIX}{i}"
            masks[name] = self._crew_mask(s, crew, self._action_pools[name]) # Use helper
        return masks

    # WAIT is always legal.
    # REFILL is legal unless refill is off or both tanks are completely full.
    # Spray (slot, regime) is legal iff the slot holds an aircraft and _can_spray says so.
    # Collisions can't be masked: both crews choose at once.
    def _crew_mask(self, s: EnvState, crew: Crew, pool: list[int]) -> np.ndarray:
        m = np.zeros(self.cfg.crew_action_n, dtype=np.int8) # only need int8 for a small enum
        m[C.NOOP_ACTION] = 1 # No-op always legal
        if crew.phase != CrewPhase.IDLE: # Busy -> Only no-op legal
            return m
        if self.cfg.enable_refill and not self._tanks_full(crew): # Can refill if not full always
            m[C.CREW_REFILL_ACTION] = 1
        for slot, jid in enumerate(pool):
            for regime in range(self.cfg.n_regimes):
                if self._can_spray(s, crew, s.jobs[jid], regime):
                    m[2 + slot * self.cfg.n_regimes + regime] = 1 # Slot math, mark job jid + regime legal, first two are no-op/refill
        return m

    # Both tanks at capacity: a refill would do nothing
    @staticmethod
    def _tanks_full(crew: Crew) -> bool:
        return crew.tank_i >= C.TANK_I_MAX and crew.tank_iv >= C.TANK_IV_MAX

    # Get the gymnasium.Discrete() action space for the parameter agent.
    # Required by parallel env API
    @functools.lru_cache(maxsize=None)
    def action_space(self, agent: str) -> spaces.Discrete:
        return spaces.Discrete(self.cfg.ramp_action_n if agent == C.RAMP
                               else self.cfg.crew_action_n)

    def __init__(self, cfg: EnvConfig | None = None):
        # Set config or initialize a new one.
        if cfg is not None:
            self.cfg = cfg
        else:
            self.cfg = EnvConfig()

        # Prepare for agents
        # The ramp appears in the agent list only when it is a learning agent.
        self.possible_agents = [C.RAMP] if self.cfg.ramp_is_agent else []
        for i in range(self.cfg.n_crews):
            self.possible_agents.append(C.CREW_PREFIX + str(i))
        self.agents: list[str] = [] # A list of the names of all current agents, may be changed as environment progresses as per docs
                                    # So set up in reset()

        self.state_: EnvState | None = None # Attribute for EnvState dataclass, default to None for init
        self._episode_pool = self._build_pool()

        # agent name -> the job ids its slots referred to in the observation it
        # is about to act on. Rebuilt by _observations() every tick.
        self._action_pools: dict[str, list[int]] = {}
        self._action_masks: dict[str, np.ndarray] = {}   # agent -> legal actions

        # Centralized critic: every agent's observation (ramp first) + global features.
        self.state_space = spaces.Box(
            low=0.0, high=1.0, dtype=np.float32,
            shape=(C.OBS_RAMP_LEN + self.cfg.n_crews * C.OBS_CREW_LEN + C.OBS_GLOBAL_LEN,)) # All observation lengths concatenated, including cent. critic

        # Track reward terms
        self.last_reward_terms = R.RewardTerms()

    # Start a new episode and set the attributes required by the ParallelEnv API.
    # Options Available:
    #  --> episode_id = int to load a specific episode, otherwise random choice from pool
    def reset(self, seed: int | None = None, options: dict | None = None):
        # Set seed if provided and load tables
        rng = np.random.default_rng(seed)
        flights, episodes, weather = _tables()

        # Determine which episode this should be
        episode_id = (options or {}).get("episode_id") # Allow options to set a specific episode id to run if desired
        if episode_id is None:
            episode_id = int(rng.choice(self._episode_pool))
        row = episodes[episodes["episode_id"] == episode_id].iloc[0] # Get the index

        # Load the weather trace
        wx_trace = self._build_wx_trace(weather, row)

        # Load the jobs
        jobs = self._build_jobs(flights, row)

        # Set up the state
        # reset() copies deice_mode, pad_setup, pad_to_runway and pad_detour
        self.state_ = EnvState(
            t=0, # time 0 to start
            jobs=jobs,
            crews=[Crew(id=i, at_gate=C.DEPOT_GATE, # Start crews at depot with full tanks
                        tank_i=C.TANK_I_MAX, tank_iv=C.TANK_IV_MAX)
                   for i in range(self.cfg.n_crews)],
            cfg=str(row["cfg"]),
            episode_id=int(episode_id),
            start_min=int(row["start_min"]),
            wx_trace=wx_trace,
            rng=rng,
            seed=seed if seed is not None else -1,
            queue=[],
            next_takeoff=0, # A plane could theoretically go immediately
            horizon=self.cfg.horizon,
            deice_mode=self.cfg.deice_mode,
            pad_setup=self.cfg.pad_setup,
            pad_to_runway=self.cfg.pad_to_runway,
            pad_detour=self.cfg.pad_detour,
            taxi_by_gate=_taxi_tables()[str(row["cfg"])],
            weather_impacts_runway=self.cfg.weather_impacts_runway,
        )

        # Aircraft already ready treatment requirement resolved
        # before he first observation.
        self._update_treatment_need(self.state_)

        # Set the agents attribute
        self.agents = list(self.possible_agents)

        # Set the observation_spaces attribute
        self.observation_spaces = {}
        for agent in self.agents:
            self.observation_spaces[agent] = self.observation_space(agent)

        # Set the action_spaces attribute
        self.action_spaces = {}
        for agent in self.agents:
            self.action_spaces[agent] = self.action_space(agent)

        if self.cfg.check_invariants:
            self.state_.check_invariants("structural")

        obs = self._observations()
        return obs, {a: {"action_mask": self._action_masks[a]} for a in self.agents}

    # Split the action dict into the crew(s) and ramp agent's choices.
    # Crews are applied in ID ORDER
    # `claimed` holds the jobs taken earlier in this same tick. When two crews
    # pick the same aircraft, the lower-numbered crew wins and the other NO-OPS.
    # [!] Lowest id wins, loser wastes tick.
    # Alternative? Both NOOP, punishes collisions harder -- potential thing to consider if division doesn't happen
    def _apply_actions(self, s: EnvState, actions: dict[str, int]) -> None:
        claimed: set[int] = set()
        for i in range(self.cfg.n_crews):
            name = f"{C.CREW_PREFIX}{i}"
            if name in actions:
                self._crew_action(s, s.crews[i], int(actions[name]), claimed)
        # The ramp acts either way; question is who chose the action.
        if not self.cfg.ramp_is_agent:
            self._ramp_action(s, self._ramp_policy(s))
        elif C.RAMP in actions:
            self._ramp_action(s, int(actions[C.RAMP]))
        self._count_idle_with_work(s)

    # Metric: a crew that is still IDLE while its
    # pool still holds an aircraft it could legally spray.
    def _count_idle_with_work(self, s: EnvState) -> None:
        for crew in s.crews:
            if crew.phase != CrewPhase.IDLE:
                continue
            pool = self._action_pools.get(f"{C.CREW_PREFIX}{crew.id}", [])
            if any(self._can_spray(s, crew, s.jobs[jid], r)
                   for jid in pool for r in range(self.cfg.n_regimes)):
                crew.idle_with_work_ticks += 1

    # NOOP or PUSH a job
    def _ramp_action(self, s: EnvState, a: int) -> None:
        if a == C.NOOP_ACTION:
            return
        pool = self._action_pools.get(C.RAMP, [])

        # 0-indexed
        slot = a - 1
        if slot >= len(pool):
            s.n_ramp_invalid += 1
            return

        # Push the job (status update, set pushed_until)
        job = s.jobs[pool[slot]]
        if s.deice_mode == "pad":
            self._release_to_pad(s, job) # Pad mode goes to pad, not right to the runway
            return
        if job.status != JobStatus.TREATED:
            s.n_ramp_invalid += 1
            return  # it expired or was re-served since the observation; no-op
        job.status = JobStatus.PUSHED
        job.released_at = s.t   # gate-out; this is what sched_dep is comparable to
        # time_to_wheels_up includes the projected queue wait; the taxi itself is
        # what the PUSHED timer covers, so take the queue term back out.
        job.pushed_until = s.t + int(OBS.time_to_wheels_up(s, job)
                                     - len(s.queue) * self.runway_sep(s))


    # The fixed release used when ramp_is_agent is False.
    # Release the most-nearly-expired treated aircraft whose holdover still
    # covers its taxi and queue wait.
    def _ramp_policy(self, s: EnvState) -> int:
        # Pad mode: push back whoever is first in line, one aircraft per tick.
        if s.deice_mode == "pad":
            return 1 if self._action_pools.get(C.RAMP) else C.NOOP_ACTION
        for i, jid in enumerate(self._action_pools.get(C.RAMP, [])):
            job = s.jobs[jid]
            if job.hot_remaining - OBS.time_to_wheels_up(s, job) > 0:
                return i + 1
        return C.NOOP_ACTION

    # The OBS_SLOTS treated jobs with the lowest hot_remaining (i.e. highest priority)
    def _ramp_pool(self, s: EnvState) -> list[Job]:
        # Pad mode: aircraft ready at their GATES, earliest scheduled departure first.
        if s.deice_mode == "pad":
            ready = [j for j in s.jobs if j.status == JobStatus.READY_AT_GATE]
            ready.sort(key=lambda j: (j.sched_dep, j.id))
            return ready[:C.OBS_SLOTS]
        treated = [j for j in s.jobs if j.status == JobStatus.TREATED]
        treated.sort(key=lambda j: (j.hot_remaining, j.id))
        return treated[:C.OBS_SLOTS]

    # The up to OBS_SLOTS waiting jobs sorted by soonest to depart with ties broken by travel time.
    # MUST sort exactly like get_crew_observation to match.
    def _crew_pool(self, s: EnvState, crew: Crew) -> list[Job]:
        waiting = [j for j in s.jobs if j.status == JobStatus.AWAITING_DEICE]
        waiting.sort(key=lambda j: (j.sched_dep - s.t,
                                    int(OBS.travel_ticks(s, crew.at_gate, j.gate)), j.id)) # Sort by closest scheduled dep time, breaking ties
                                                                              # By travel time
        return waiting[:C.OBS_SLOTS] # Stops at the end of array without an error if < OBS_SLOTS jobs are waiting

    # Selecting to spray a job does not YET subtract the fluid types. That happens when the spray finishes.
    def _crew_action(self, s: EnvState, crew: Crew, a: int,
                     claimed: set[int] | None = None) -> None:
        # Busy crews ignore input
        if crew.phase != CrewPhase.IDLE or a == C.NOOP_ACTION:
            return

        # Chose to refill tanks; do not update tank amounts YET, wait until time has completed
        if a == C.CREW_REFILL_ACTION:
            if not self.cfg.enable_refill or self._tanks_full(crew):   # matches the mask
                crew.n_invalid_actions += 1
                return
            crew.phase = CrewPhase.REFILLING
            crew.at_gate = C.DEPOT_GATE
            crew.busy_until = s.t + C.REFILL_TIME
            crew.n_refills += 1
            return

        slot, regime = divmod(a - 2, self.cfg.n_regimes)

        # The pool AS THE CREW SAW IT, not as it is now.
        pool = self._action_pools.get(f"{C.CREW_PREFIX}{crew.id}", [])
        if slot >= len(pool):
            crew.n_invalid_actions += 1
            return  # Empty slot: a no-op

        job_id = pool[slot]
        if claimed is not None and job_id in claimed:
            crew.n_collisions += 1
            return  # Another crew took this aircraft first this tick; no-op

        job = s.jobs[job_id]
        if not self._can_spray(s, crew, job, regime): # Not a valid action, no-op
            crew.n_invalid_actions += 1
            return

        if claimed is not None:
            claimed.add(job_id)

        # If valid, serve the job
        if job.first_assigned_at is None:
            job.first_assigned_at = s.t
        job.status = JobStatus.IN_SERVICE
        job.served_by = crew.id
        crew.serving = job.id
        crew.regime = regime
        crew.phase = CrewPhase.TRAVELING # Crew must travel to the plane first
        crew.busy_until = s.t + max(1, int(OBS.travel_ticks(s, crew.at_gate, job.gate))) # Travel (gate) or bay setup (pad), at least 1
        if s.deice_mode == "gate":
            crew.at_gate = job.gate  # Set to the destination at dispatch. Pad crews never leave the pad.

    # Is applying regime to job a valid choice?
    def _can_spray(self, s: EnvState, crew: Crew, job: Job, regime: int) -> bool:
        # Job in wrong phase --> Invalid
        if job.status != JobStatus.AWAITING_DEICE:
            return False
        # Regime not available choice --> Invalid
        if regime >= self.cfg.n_regimes:
            return False
        # Heavy --> No legal regime exists
        if s.intensity == C.INTENSITY_HEAVY:
            return False
        # Below valid temperature --> Invalid
        if regime == C.REGIME_TYPE_I_IV and s.oat_f < C.TYPE_IV_LOUT_F:
            return False
        # Out of fluid --> Invalid
        if self.cfg.enable_refill:
            if crew.tank_i < C.GAL_I[job.size]:
                return False
            if regime == C.REGIME_TYPE_I_IV and crew.tank_iv < C.GAL_IV[job.size]:
                return False
        return True

    # When type IV is used both fluids need to be applied
    def _spray_ticks(self, size: int, regime: int) -> int:
        ticks = C.SPRAY_I[size]
        if regime == C.REGIME_TYPE_I_IV:
            ticks += C.SPRAY_IV[size]
        return int(ticks)

    # BOARDING -> AWAITING_DEICE the moment the aircraft is ready, or straight to
    # TREATED when the environment is configured for the real-world rule and
    # nothing is falling on it.
    def _complete_boarding(self, s: EnvState) -> None:
        for job in s.jobs:
            if job.status == JobStatus.BOARDING and s.t >= job.ready_at:
                job.status = self._ready_status() # Accounts for pad mode
        self._update_treatment_need(s)

    # Decide which waiting aircraft actually require de-icing.
    def _update_treatment_need(self, s: EnvState) -> None:
        if self.cfg.require_deice_always:
            return                                   # Every job keeps needs_deice=True

        snowing = s.intensity != C.INTENSITY_NONE
        for job in s.jobs:
            if job.status == JobStatus.AWAITING_DEICE and not snowing and not job.needs_deice:
                # Nothing falling and nothing has fallen on it: ready to push.
                job.status = JobStatus.TREATED
                job.hot_remaining = C.HOT_SCALE      # unbounded; never ticked (see below)
            elif snowing and not job.needs_deice and job.status in (
                    JobStatus.BOARDING, JobStatus.READY_AT_GATE,
                    JobStatus.AWAITING_DEICE, JobStatus.TREATED):
                # Pad mode: READY_AT_GATE only gets flagged; the ramp routes it at release.
                # It has started snowing on an aircraft still at the gate.
                job.needs_deice = True
                if job.status == JobStatus.TREATED and job.regime_used is None:
                    job.status = JobStatus.AWAITING_DEICE
                    job.hot_remaining = 0


    # Update CREW timers to account for finishes in traveling, spraying, refilling,
    # and breakdowns if enabled.
    def _resolve_crew_timers(self, s: EnvState) -> None:
        for crew in s.crews:
            # Trigger a break-down probabilistically if the crew is not already out of service
            if self.cfg.enable_breakdowns and crew.phase not in (
                    CrewPhase.OUT_OF_SERVICE,) and s.rng.random() < C.P_BREAKDOWN:
                self._break_down(s, crew)
                continue

            # Idle crews do what they do and so do crews still busy at the new time
            if crew.phase == CrewPhase.IDLE or crew.busy_until > s.t:
                continue

            # If the crew is now done traveling, let them spray the job.
            if crew.phase == CrewPhase.TRAVELING:
                job = s.jobs[crew.serving]
                crew.phase = CrewPhase.SPRAYING
                crew.busy_until = s.t + self._spray_ticks(job.size, crew.regime)

            # If time to stop spraying, finish it (apply fluid, change job status, etc.)
            elif crew.phase == CrewPhase.SPRAYING:
                self._finish_spray(s, crew)

            else:  # REFILLING or back in service
                if crew.phase == CrewPhase.REFILLING:
                    crew.tank_i, crew.tank_iv = C.TANK_I_MAX, C.TANK_IV_MAX
                crew.phase = CrewPhase.IDLE
                crew.busy_until = None

    # Called stochastically if breakdowns are enabled; jobs go back in the pool.
    # Crew becomes out of service for a random selection in 20 - 60 ticks
    def _break_down(self, s: EnvState, crew: Crew) -> None:
        # Cancel the serving of the job if the crew is active
        if crew.serving is not None:
            job = s.jobs[crew.serving]
            job.status = JobStatus.AWAITING_DEICE
            job.served_by = None
            job.hot_remaining = 0
            job.regime_used = None
        crew.phase = CrewPhase.OUT_OF_SERVICE
        crew.n_breakdowns += 1
        crew.serving, crew.regime = None, None
        crew.busy_until = s.t + int(s.rng.integers(*C.OOS_DURATION))

    # Apply fluid, set HOT, update attributes like served by, etc
    def _finish_spray(self, s: EnvState, crew: Crew) -> None:
        job = s.jobs[crew.serving]
        regime = crew.regime

        # Only increment respray count if this job has needed to be resprayed
        if job.respray_count > 0:
            s.n_resprays += 1

        # Update fluid amounts on job and in tanks based on regime
        job.fluid_i += C.GAL_I[job.size]
        crew.tank_i = max(0.0, crew.tank_i - C.GAL_I[job.size])
        if regime == C.REGIME_TYPE_I_IV:
            job.fluid_iv += C.GAL_IV[job.size]
            crew.tank_iv = max(0.0, crew.tank_iv - C.GAL_IV[job.size])

        # Update status, HOT, served by, mark regime
        if s.deice_mode == "pad":
            # Leave the bay straight for the runway. released_at was set at pushback.
            job.status = JobStatus.PUSHED
            job.pushed_until = s.t + s.pad_to_runway
        else:
            job.status = JobStatus.TREATED
        job.regime_used = regime
        job.hot_at_spray = float(OBS.predicted_hot(s.intensity, s.oat_f, regime))
        job.hot_remaining = job.hot_at_spray
        job.served_by = None

        # Update crew attributes
        crew.phase, crew.serving, crew.regime, crew.busy_until = \
            CrewPhase.IDLE, None, None, None

    # Move jobs that have finished taxiing to the queue
    def _advance_taxi(self, s: EnvState) -> None:
        for job in s.jobs:
            if job.status == JobStatus.PUSHED and job.pushed_until <= s.t:
                job.status = JobStatus.IN_QUEUE
                job.pushed_until = None
                s.queue.append(job.id)
            if job.status in (JobStatus.RETURNING, JobStatus.TO_PAD) and job.pushed_until <= s.t:
                job.status = JobStatus.AWAITING_DEICE   # Back at the gate, or arrived at the pad
                job.pushed_until = None

    # Minutes between consecutive departures right now.
    # Constant unless the config says snow degrades the runway.
    def runway_sep(self, s: EnvState) -> int:
        return OBS.runway_sep(s)   # one definition, shared with the observations

    def runway_is_closed(self, s: EnvState) -> bool:
        return s.t < s.runway_closed_until

    # Accumulate snow and plow when it piles up. Runs before _runway each tick.
    def _update_runway_state(self, s: EnvState) -> None:
        if not self.cfg.enable_runway_closures:
            return
        if self.runway_is_closed(s):
            return                                   # already shut, nothing accrues
        s.snow_since_plow += C.SNOW_ACCUM_PER_TICK.get(s.intensity, 0.0)
        if s.snow_since_plow >= C.PLOW_TRIGGER:
            s.snow_since_plow = 0.0
            s.runway_closed_until = s.t + C.CLOSURE_DURATION
            s.n_closures += 1

    # Depart the plane at the front of the queue if allowable
    def _runway(self, s: EnvState) -> None:
        if self.runway_is_closed(s):
            return                                   # plow in progress
        if s.queue and s.t >= s.next_takeoff:
            job = s.jobs[s.queue.pop(0)]
            job.status = JobStatus.DEPARTED
            job.departed_at = s.t
            # Keep the margin it took off with.
            if job.regime_used is not None:
                job.hot_at_departure = float(job.hot_remaining)
            job.hot_remaining = 0
            s.n_departed += 1
            s.next_takeoff = s.t + self.runway_sep(s)

    # Length of the leg back to where it can be resprayed.
    def _return_ticks(self, s, job) -> int:
        if s.deice_mode == "pad":
            return int(s.pad_to_runway) # Just needs to go back to the pad, not the gate
        return int(s.taxi_by_gate.get(job.gate, C.TAXI_FLOOR_DEFAULT))

    # Gate -> pad taxi: the part of the gate's taxi that isn't the pad -> runway
    # leg, plus the detour into a bay. Gate -> runway via the pad = floor + detour.
    def _gate_to_pad(self, s: EnvState, job: Job) -> int:
        floor = int(s.taxi_by_gate.get(job.gate, C.TAXI_FLOOR_DEFAULT))
        return max(1, floor - s.pad_to_runway + s.pad_detour)

    # Status an aircraft enters when it finishes boarding.
    def _ready_status(self) -> JobStatus:
        return JobStatus.READY_AT_GATE if self.cfg.deice_mode == "pad" else JobStatus.AWAITING_DEICE

    # Pad-mode pushback. Aircraft that need treatment taxi to the pad; clean ones
    # (realistic preset only) taxi straight to the runway.
    def _release_to_pad(self, s: EnvState, job: Job) -> None:
        if job.status != JobStatus.READY_AT_GATE:
            s.n_ramp_invalid += 1
            return
        job.released_at = s.t
        if job.needs_deice:
            job.status = JobStatus.TO_PAD
            job.pushed_until = s.t + self._gate_to_pad(s, job)
        else:
            job.status = JobStatus.PUSHED
            job.pushed_until = s.t + int(s.taxi_by_gate.get(job.gate, C.TAXI_FLOOR_DEFAULT))

    # Tick down HOT on jobs.
    # If HOT == 0, return the job back to the queue and mark it as needing a respray.
    def _tick_holdover(self, s: EnvState) -> None:
        # Respect config
        if not self.cfg.enable_hot_expiry:
            return
        from state import HOT_TICKING_STATUSES # Only TREATED/PUSHED/IN-QUEUE have fluid applied and HOTs that can tick
        rate = self._burn_rate(s)
        for job in s.jobs:
            if job.status not in HOT_TICKING_STATUSES:
                continue
            if job.regime_used is None:
                continue        # never sprayed, so there is no holdover to run out
            job.hot_remaining -= rate(job)
            if job.hot_remaining > 0:
                continue
            # Expired. Record where.
            if job.status == JobStatus.TREATED:
                s.n_expiries_gate += 1
            elif job.status == JobStatus.PUSHED:
                s.n_expiries_taxi += 1
            else:
                s.n_expiries_queue += 1

            # Back to the pool, and it leaves the runway queue if it
            # had got that far
            if job.id in s.queue:
                s.queue.remove(job.id)
            if job.status in (JobStatus.PUSHED, JobStatus.IN_QUEUE):
                job.status = JobStatus.RETURNING
                job.pushed_until = s.t + self._return_ticks(s, job)
            else:  # TREATED: already at the gate
                job.status = JobStatus.AWAITING_DEICE
                job.pushed_until = None
            job.hot_remaining = 0
            job.regime_used = None
            job.respray_count += 1
            s.n_expiries += 1

    # How fast a tick of real time eats a tick of holdover, per regime.
    # Computed once per tick rather than per job: it depends only on the weather
    # now versus the weather the job was sprayed in.
    # Returns {regime: rate}.
    def _burn_rate(self, s: EnvState) -> dict[int, float]:
        # Current predicted HOTs
        now = {r: OBS.predicted_hot(s.intensity, s.oat_f, r)
               for r in (C.REGIME_TYPE_I, C.REGIME_TYPE_I_IV)}

        def rate(job) -> float:
            h_now = now.get(job.regime_used, 0.0)
            if h_now <= 0.0:
                return C.HOT_BURN_MAX              # No certified holdover at all
            return min(job.hot_at_spray / h_now, C.HOT_BURN_MAX)
        return rate

    # Cancel remaining jobs if time has run out
    def _cancel_remaining(self, s: EnvState) -> None:
        from state import TERMINAL_STATUSES
        for job in s.jobs:
            if job.status in TERMINAL_STATUSES:  # Cancel only if not already departed or canceled
                continue
            if job.served_by is not None:
                s.crews[job.served_by].phase = CrewPhase.IDLE
                s.crews[job.served_by].serving = None
                s.crews[job.served_by].regime = None
                s.crews[job.served_by].busy_until = None
                job.served_by = None
            job.cancelled_from = job.status   # Why it never left.
            job.status = JobStatus.CANCELLED
            job.pushed_until = None
        s.queue.clear()

    # Create a simple snapshot of the state with what reward computation actually needs to avoid using deepcopy($$$)
    def _state_snapshot(self):
        state_array = []
        for job in self.state_.jobs:
            state_array.append(JobSnapshot(status=job.status, respray_count=job.respray_count, fluid_i=job.fluid_i, fluid_iv=job.fluid_iv))
        return state_array

    # Returns the observation dictionary, reward dictionary, terminated dictionary, truncated dictionary
    # and info dictionary, where each dictionary is keyed by the agent.
    def step(self, actions: dict[str, int]):
        s = self.state_

        # No agents, therefore no actions
        if not self.agents:
            return {}, {}, {}, {}, {}

        # Create a copy of the old state to later base reward deltas off of.
        # Snapshot of per-job (status, respray_count, fluid_i, fluid_iv)
        old_state = self._state_snapshot()

        # Step 1: Apply Actions at time t
        # Crews = Pick job or head to depot.
        # Ramp releases a treated aircraft if one exists.
        self._apply_actions(s, actions)

        # Step 2: Advance time to t + 1
        s.t += 1

        # Step 3: Resolve all jobs that should no longer be BOARDING to AWAITING_DEICE
        self._complete_boarding(s)

        # Step 4: Identify needs to transition travel -> spray, spray -> treated, refill done, back in service
        #         based on the new time that it now is.
        self._resolve_crew_timers(s)

        # Step 5: Taxi Timers -> Determine which planes can transition from PUSHED -> IN QUEUE based on taxii time.
        self._advance_taxi(s)

        # Step 6: Runway: Let front of queue depart if slot is open.
        self._update_runway_state(s)
        self._runway(s)

        # Step 7: Holdover: Tick everyone down. Anything that hits 0 --> AWAITING_DEICE and expiries++
        self._tick_holdover(s)

        # Step 8: If t is now end of episode, whatever is on ground == canceled
        done = s.t >= self.cfg.horizon
        if done:
            self._cancel_remaining(s)

        if self.cfg.check_invariants:
            s.check_invariants("structural")

        # Compute the rewards for each agent
        rewards = self._reward(old_state, s, actions)

        # Set terminations if done
        terminations = {a: done for a in self.agents}

        # Environment does not truncate
        truncations = {a: False for a in self.agents}

        # Gather observations based on current state (also rebuilds pools and masks)
        obs = self._observations()

        # Legal actions for the NEXT step, used for centralized training
        infos = {a: {"action_mask": self._action_masks[a]} for a in self.agents}

        # Clear agents if done to prevent illegal continuation
        if done:
            self.agents = []

        return obs, rewards, terminations, truncations, infos


    # Compute the reward for each agent, shared
    # prev is a snapshot of the state as an array of (status, respray_count, fluid_i, fluid_iv)
    def _reward(self, prev, s: EnvState, actions: dict) -> dict[str, float]:
        self.last_reward_terms = R.step_terms(prev, s, self.cfg.reward)
        shared = self.last_reward_terms.total
        return {a: shared for a in self.agents}

    # For now, only handles simple string based printout.
    def render(self):
        s = self.state_
        if self.cfg.render_mode == "ansi":
            return str(s)
        if self.cfg.render_mode == "human":
            print(s)
        return None

    # Nothing to close in this environment; do nothing.
    def close(self):
        pass

    # Centralized critic input (shape = self.state_space)
    # Ramp view is included even when the ramp isn't an agent:
    # its the place treated aircraft and their holdover margins appear.
    def state(self) -> np.ndarray:
        s = self.state_
        parts = [OBS.get_ramp_observation(s)] # Ramp observations if enabled
        parts += [OBS.get_crew_observation(s, i) for i in range(self.cfg.n_crews)] # Concatenated crew observations
        parts.append(OBS.get_global_features(s)) # Additional features for centralized training
        return np.concatenate(parts).astype(np.float32)

#if __name__ == "__main__":