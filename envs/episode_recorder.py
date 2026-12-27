import sys
import functools
import json
from pathlib import Path
import pandas as pd
import numpy as np
import csv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, for constants.py
import constants as C
import observations as OBS
from state import EnvState, JobStatus, CrewPhase, gate_delay, wheels_up_delay

# Loaded on first use rather than at import
@functools.lru_cache(maxsize=1)
def _episodes():
    return pd.read_parquet(C.EPISODE_INDEX_PATH).set_index("episode_id")

# Mean drive between two different gates.
@functools.lru_cache(maxsize=1)
def _mean_travel() -> float:
    m = OBS._travel_matrix()[0]
    return float(m[~np.eye(len(m), dtype=bool)].mean())

# A crew in either phase is off the ramp and can't take an aircraft.
OFF_RAMP = (CrewPhase.REFILLING, CrewPhase.OUT_OF_SERVICE)

# Why an aircraft was still on the ground at the horizon
CANCEL_CAUSES = {
    "unserved":   (JobStatus.BOARDING, JobStatus.AWAITING_DEICE,    # no crew ever got to it (this time round);
                   JobStatus.READY_AT_GATE, JobStatus.TO_PAD),      # pad mode: still at the gate or on the way to the pad
    "in_service": (JobStatus.IN_SERVICE,),                         # a crew was driving to or spraying it
    "treated":    (JobStatus.TREATED,),                            # sprayed, never released
    "released":   (JobStatus.PUSHED, JobStatus.IN_QUEUE, JobStatus.RETURNING),          # released too late to make the runway
}

class EpisodeRecorder:
    def __init__(self, agent, seed=None, run_id=None):
        """
        Identifies agent (e.g. ramp, crew_i), the seed used for the env if any and
        a run id if one is provided.
        """
        self.agent = agent
        self.seed = seed
        self.run_id = run_id
        self.episode_id = None
        self.date = None
        self.start_min = None
        self.cfg = None
        self.season = None

        self.max_intensity = None
        self.snow_hrs = None

        self.queue_length_sum = 0  # sum of the queue lengths
        self.no_of_ticks = 0  # number of ticks seen
        self.largest_queue_len = 0  # largest queue length
        self.phase_ticks = {phase: 0 for phase in CrewPhase}

        # RUNWAY queue rarely exceeds two or three aircraft at BUF,
        # Pool of aircraft waiting moves more with load
        self.waiting_sum = 0
        self.largest_waiting = 0

        # Crews off the ramp at the same time.
        self.refill_overlap_ticks = 0   # ticks with 2+ crews REFILLING at once
        self.no_crew_ticks = 0          # ticks with EVERY crew refilling or out of service

        # Demand, set by start() from the job list
        self.n_narrowbody = None
        self.demand_crew_min = None
        self.load_factor = None

        # Set by start() from the EnvConfig
        self.env_cfg = None
        self.n_crews = None

        # Running per-term reward breakdown, if tick() is given one.
        self.reward_terms = None

        self.return_total = 0.0  # all rewards over the episode
        self.return_ramp = 0.0  # reward of the ramp agent
        self.saw_ramp = False   # False when the ramp is a fixed rule, not an agent
        self.return_crews = 0.0  # reward of the crew agents

    def start(self, state, env_cfg=None):
        """
        Takes an EnvState and captures the episode identity
        (e.g. things that can't be recovered from the final state).
        env_cfg is the EnvConfig the episode is running under; without it the
        row cannot say which configuration produced it.
        """
        if env_cfg is not None:
            self.env_cfg = env_cfg
            self.n_crews = env_cfg.n_crews
        self.episode_id = state.episode_id
        self.start_min = state.start_min
        self.cfg = state.cfg

        episodes = _episodes()
        if state.episode_id in episodes.index:  # checks if episode's ID is in the table
            row = episodes.loc[state.episode_id]
            self.date = row["date"].date().isoformat()
            self.season = int(row["season"])

        intensities = []
        for line in state.wx_trace:
            intensities.append(line["intensity"])
        self.max_intensity = max(intensities)

        self.snow_hrs = 0
        for i in intensities:
            if i > 0:
                self.snow_hrs += 1

        # Load: crew-minutes the schedule asks for against crew-minutes available.
        # Every aircraft is charged a Type I + IV spray (Type I alone is dominated)
        # plus the mean drive.
        self.n_narrowbody = sum(1 for j in state.jobs if j.size == C.SIZE_NARROWBODY)
        travel = _mean_travel()
        self.demand_crew_min = sum(C.SPRAY_I[j.size] + C.SPRAY_IV[j.size] + travel
                                   for j in state.jobs)
        n_crews = self.n_crews if self.n_crews is not None else len(state.crews)
        horizon = self.env_cfg.horizon if self.env_cfg is not None else C.HORIZON
        self.load_factor = self.demand_crew_min / (n_crews * horizon)

    def tick(self, state, rewards=None, terms=None):
        """
        Takes an env states, optionally a rewards dict of str -> float mapping the
        reward received by each agent at the time stick, and optionally the
        RewardTerms for this step (env.last_reward_terms) so the row can say
        which term the return came from.
        """
        self.no_of_ticks += 1
        current_q = len(state.queue)
        self.queue_length_sum += current_q
        if current_q > self.largest_queue_len:
            self.largest_queue_len = current_q

        waiting = sum(1 for j in state.jobs if j.status == JobStatus.AWAITING_DEICE)
        self.waiting_sum += waiting
        if waiting > self.largest_waiting:
            self.largest_waiting = waiting

        for crew in state.crews:
            self.phase_ticks[crew.phase] += 1

        # Both crews leaving for the depot together is coordination failure
        refilling = sum(1 for c in state.crews if c.phase == CrewPhase.REFILLING)
        if refilling >= 2:
            self.refill_overlap_ticks += 1
        if all(c.phase in OFF_RAMP for c in state.crews):
            self.no_crew_ticks += 1

        if terms is not None:
            self.reward_terms = terms if self.reward_terms is None else self.reward_terms + terms

        if rewards is not None:
            reward_ramp = 0.0
            reward_crew_total = 0.0
            crew_count = 0
            for item, rew in rewards.items():
                if item == "ramp":
                    reward_ramp += rew
                if item.startswith("crew"):
                    reward_crew_total += rew
                    crew_count += 1

            if crew_count > 0:
                crew_reward = reward_crew_total / crew_count  # the average of all crews
            else:
                crew_reward = 0.0  # since count is 0

            if C.RAMP in rewards:
                self.saw_ramp = True
            self.return_ramp += reward_ramp
            self.return_crews += crew_reward
            # Rewards are shared
            values = list(rewards.values())
            self.return_total += values[0] if values else 0.0

    def finish(self, state):
        """
        A dict that returns all the info. It's an episode summary
        """
        # outcomes
        n_jobs = len(state.jobs)
        n_departed = state.n_departed
        n_cancelled = state.n_cancelled
        departed_rate = n_departed / n_jobs if n_jobs > 0 else 0.0

        n_on_time = 0
        n_within_15 = 0
        delay_list = []
        # failure modes
        n_expiries = state.n_expiries
        n_resprays = state.n_resprays
        n_downline_cancelled = 0
        for job in state.jobs:
            if job.has_downline and job.status == JobStatus.CANCELLED:
                n_downline_cancelled += 1
            if job.status == JobStatus.DEPARTED:
                # gate_delay is released_at - sched_dep now
                delay = gate_delay(job)
                if delay <= 0:  # on time or early
                    n_on_time += 1
                if delay <= 15:  # the DOT convention
                    n_within_15 += 1
                # Clipped at zero: an early pushback must not offset a late one
                delay_list.append(max(0, delay))

        max_delay = max(delay_list) if delay_list != [] else None
        total_delay = 0
        for d in delay_list:
            total_delay += d
        mean_delay = total_delay / len(delay_list) if delay_list != [] else None
        p95_delay = float(np.percentile(delay_list, 95)) if delay_list != [] else None

        # Wheels-up delay: departed_at - (sched_dep + this gate's taxi floor), builds in taxi to sched_dep
        # Same clock in gate and pad mode, allowing for comparison to be valid.
        # gate delay is not valid (pad-mode aircraft push back before they are de-iced).
        # Clipped at zero like gate delay.
        wu_list = [max(0, wheels_up_delay(j, state.taxi_by_gate))
                   for j in state.jobs if j.status == JobStatus.DEPARTED]
        wu_within_15 = sum(1 for d in wu_list if d <= 15)
        mean_wu_delay = float(np.mean(wu_list)) if wu_list else None
        p95_wu_delay = float(np.percentile(wu_list, 95)) if wu_list else None

        # Cost
        gal_type_i = 0.0  # total gallons of type 1 fluid used
        gal_type_iv = 0.0  # total gallon of type 4 fluid used
        for job in state.jobs:
            gal_type_i += job.fluid_i
            gal_type_iv += job.fluid_iv

        mean_queue_len = self.queue_length_sum / self.no_of_ticks if self.no_of_ticks != 0 else None
        max_queue_len = self.largest_queue_len
        mean_waiting = self.waiting_sum / self.no_of_ticks if self.no_of_ticks != 0 else None
        max_waiting = self.largest_waiting

        # Wait for FIRST service, over the aircraft a crew ever reached.
        waits = [j.first_assigned_at - j.ready_at for j in state.jobs
                 if j.first_assigned_at is not None]
        n_never_served = sum(1 for j in state.jobs
                             if j.needs_deice and j.first_assigned_at is None)

        # Holdover left at wheels-up: how close the race was for the ones that won it
        margins = [j.hot_at_departure for j in state.jobs if j.hot_at_departure is not None]

        cancel = {cause: 0 for cause in CANCEL_CAUSES}
        for job in state.jobs:
            for cause, statuses in CANCEL_CAUSES.items():
                if job.cancelled_from in statuses:
                    cancel[cause] += 1

        # Fluid mix.
        n_sprays = 0
        n_sprays_iv = 0
        for job in state.jobs:
            n_sprays += round(job.fluid_i / C.GAL_I[job.size])
            n_sprays_iv += round(job.fluid_iv / C.GAL_IV[job.size])

        crew_keys = ("n_collisions", "n_invalid_actions", "idle_with_work_ticks",
                     "n_refills", "n_breakdowns")
        per_crew = {k: [getattr(c, k) for c in state.crews] for k in crew_keys}

        # Share of crew-ticks spent driving to or spraying an aircraft
        crew_ticks = len(state.crews) * self.no_of_ticks
        busy = self.phase_ticks[CrewPhase.TRAVELING] + self.phase_ticks[CrewPhase.SPRAYING]
        crew_busy_frac = busy / crew_ticks if crew_ticks else None

        return {
            "run_id": self.run_id,
            "agent": self.agent,
            "seed": self.seed,
            "episode_id": self.episode_id,
            "date": self.date,
            "start_min": self.start_min,
            "cfg": self.cfg,
            "season": self.season,

            "max_intensity": self.max_intensity,
            "snow_hrs": self.snow_hrs,

            "n_crews": self.n_crews,
            "deice_mode": state.deice_mode,
            "drain": self.env_cfg.drain if self.env_cfg is not None else None,
            "fixed_intensity": self.env_cfg.fixed_intensity if self.env_cfg is not None else None,
            "env_config": json.dumps(self.env_cfg.to_dict(), default=str) if self.env_cfg is not None else None,

            # demand
            "n_jobs": n_jobs,
            "n_narrowbody": self.n_narrowbody,
            "demand_crew_min": self.demand_crew_min,
            "load_factor": self.load_factor,

            # outcomes
            "n_departed": n_departed,
            "n_cancelled": n_cancelled,
            "departed_rate": departed_rate,
            "n_on_time": n_on_time,
            "n_within_15": n_within_15,
            # Over ALL jobs, so a cancellation counts as a miss rather than vanishing
            "otp15_rate": n_within_15 / n_jobs if n_jobs > 0 else None,
            "mean_delay": mean_delay,
            "p95_delay": p95_delay,
            "max_delay": max_delay,
            "mean_wu_delay": mean_wu_delay,
            "p95_wu_delay": p95_wu_delay,
            "wu_within_15": wu_within_15,
            "wu_otp15_rate": wu_within_15 / n_jobs if n_jobs > 0 else None,

            # why the cancellations happened; sums to n_cancelled
            "n_cancelled_unserved": cancel["unserved"],
            "n_cancelled_in_service": cancel["in_service"],
            "n_cancelled_treated": cancel["treated"],
            "n_cancelled_released": cancel["released"],

            # service
            "n_never_served": n_never_served,
            "mean_wait_first_service": float(np.mean(waits)) if waits else None,
            "p95_wait_first_service": float(np.percentile(waits, 95)) if waits else None,

            # the race
            "n_expiries": n_expiries,
            "n_expiries_gate": state.n_expiries_gate,
            "n_expiries_taxi": state.n_expiries_taxi,
            "n_expiries_queue": state.n_expiries_queue,
            "n_resprays": n_resprays,
            "n_downline_cancelled": n_downline_cancelled,
            "mean_hot_margin": float(np.mean(margins)) if margins else None,
            "min_hot_margin": float(min(margins)) if margins else None,

            # fluid
            "gal_type_i": gal_type_i,
            "gal_type_iv": gal_type_iv,
            "n_sprays_type_i": n_sprays - n_sprays_iv,
            "n_sprays_type_i_iv": n_sprays_iv,

            # crews
            "crew_idle_ticks": self.phase_ticks[CrewPhase.IDLE],
            "crew_travel_ticks": self.phase_ticks[CrewPhase.TRAVELING],
            "crew_spray_ticks": self.phase_ticks[CrewPhase.SPRAYING],
            "crew_refill_ticks": self.phase_ticks[CrewPhase.REFILLING],
            "crew_oos_ticks": self.phase_ticks[CrewPhase.OUT_OF_SERVICE],
            "crew_busy_frac": crew_busy_frac,
            **{k: sum(v) for k, v in per_crew.items()},
            "per_crew": json.dumps(per_crew),

            # coordination
            "refill_overlap_ticks": self.refill_overlap_ticks,
            "no_crew_ticks": self.no_crew_ticks,
            "n_ramp_invalid": state.n_ramp_invalid,

            # runway
            "mean_queue_len": mean_queue_len,
            "max_queue_len": max_queue_len,
            "n_closures": state.n_closures,
            "mean_waiting": mean_waiting,
            "max_waiting": max_waiting,

            "return_total": self.return_total,
            # None when the ramp is a fixed rule: it earns nothing, and 0.0 would read as a score
            "return_ramp": self.return_ramp if self.saw_ramp else None,
            "return_crews": self.return_crews,
            **(self.reward_terms.as_dict("reward_") if self.reward_terms is not None else {})
        }


def append_row(row, path=C.TRAIN_RESULTS_PATH):
    """
    Appends a row to an APPEND only csv used to record episodes.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    new = not path.exists()

    if not new:
        with open(path, newline="") as f:
            header = next(csv.reader(f), [])
        if header != list(row.keys()):
            missing = [k for k in header if k not in row]
            extra = [k for k in row if k not in header]
            raise ValueError(
                f"{path.name} has different columns than this row "
                f"(missing {missing}, extra {extra}"
                f"{', same columns in a different order' if not missing and not extra else ''}); "
                f"write to a new file")

    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if new:
            writer.writeheader()
        writer.writerow(row)


if __name__ == "__main__":
    from random_state_generator import make_fake_state

    rec = EpisodeRecorder(agent="test", seed=0, run_id="dev")

    # print(vars(rec))
    # test start()
    start = make_fake_state(seed=0, t=0)
    rec.start(start)
    rec.tick(start, {"ramp": 100.0, "crew0": 100.0, "crew1": 100.0})
    rec.tick(make_fake_state(seed=1), {"ramp": -25.0, "crew0": -25.0, "crew1": -25.0})
    rec.tick(make_fake_state(seed=2), {"ramp": 15.0, "crew0": 15.0, "crew1": 15.0})

    """
    print(
        "episode", rec.episode_id, 
          "date:", rec.date,
          "season:", rec.season, 
          "cfg:", rec.cfg, 
          "start_min:", rec.start_min,
          "intensities:", [h["intensity"] for h in start.wx_trace],
          "max_intensity:", rec.max_intensity,
          "snow_hrs:", rec.snow_hrs
        )

    test tick
    start = make_fake_state(seed=1)
    print(
        "current queue:", len(start.queue),
        "crew phases:", [c.phase.name for c in start.crews],
        )

    print("ticks:", rec.no_of_ticks)
    print("sum of queue length:", rec.queue_length_sum, "largest queue length:", rec.largest_queue_len)
    print("phases ticks:", rec.phase_ticks)
    print("total reward:", rec.return_total, "crew reward:", rec.return_crews, "ramp reward:", rec.return_ramp)
    """
    final = make_fake_state(seed=0, t=C.HORIZON)
    row = rec.finish(final)
    for k, v in row.items():
        print(k, "=", v)

    out = C.RESULTS_DIR / "test_episodes.csv"
    append_row(row, out)
    print("wrote to", out)
    """
    print(row)
    print("statuses:", [job.status.name for job in final.jobs])
    print("downline:", [job.has_downline for job in final.jobs])
    print("delays:", [job.departed_at - job.sched_dep for job in final.jobs if job.status.name == "DEPARTED"])
    print("gal_type_I:", [job.fluid_i for job in final.jobs])
    print("gal_type_IV:", [job.fluid_iv for job in final.jobs])
    """