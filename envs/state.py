import enum
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, for constants.py
import constants as C

class JobStatus(enum.IntEnum):
    BOARDING = 0        # Not yet ready; t < ready_at
    AWAITING_DEICE = 1  # Ready AND in the crew-visible pool
    IN_SERVICE = 2      # A crew is traveling to it or spraying it
    TREATED = 3         # Sprayed, HOT ticking, ramp-visible
    PUSHED = 4          # Released, taxiing to the hold short line
    IN_QUEUE = 5        # At the runway, awaiting a takeoff slot
    DEPARTED = 6        # Terminal, success
    CANCELLED = 7       # Terminal, still on ground at end of episode
    RETURNING = 8       # HOT has expired when the job is pushed/in_queue and
                        # the plane needs a return trip.
    READY_AT_GATE = 9   # Pad mode only: Boarded, waiting for pushback
    TO_PAD = 10         # Pad mode only: Pushed, taxiing gate → pad


class CrewPhase(enum.IntEnum):
    IDLE = 0            # Available, parked at at_gate
    TRAVELING = 1       # En route; at_gate already set to destination
    SPRAYING = 2        # On the aircraft
    REFILLING = 3       # At depot
    OUT_OF_SERVICE = 4  # Broken down

# Terminal
TERMINAL_STATUSES = (JobStatus.DEPARTED, JobStatus.CANCELLED)
# A job in one of these has been sprayed and is counting down
HOT_TICKING_STATUSES = (JobStatus.TREATED, JobStatus.PUSHED, JobStatus.IN_QUEUE)
# The plane is traveling on the ground
TAXIING_STATUSES = (JobStatus.PUSHED, JobStatus.RETURNING, JobStatus.TO_PAD)

@dataclass
class Job:
    id: int                 # Index into EnvState.jobs
    gate: int               # Internal 0-based gate index, see constants.GATE_LABELS
    size: int               # Size class, C.SIZE_REGIONAL or C.SIZE_NARROWBODY
    sched_dep: int          # Tick of scheduled departure, RELATIVE to episode start
    ready_at: int           # Tick boarding completes, RELATIVE to episode start
    has_downline: bool      # The tail has a later flight the same day
    status: JobStatus = JobStatus.BOARDING
    hot_remaining: float = 0.0      # Ticks of holdover left; 0 unless sprayed.
                                    # Float because it is consumed at a weather-
                                    # dependent RATE, not one tick per tick.
    regime_used: int | None = None  # C.REGIME_TYPE_I or C.REGIME_TYPE_I_IV
    hot_at_spray: float = 0.0  # Holdover this job was GRANTED when sprayed.
                                    # Needed because the burn rate is the ratio of
                                    # what the spray was worth to what the current
                                    # hour is worth.
    served_by: int | None = None    # Crew id currently working it
    pushed_until: int | None = None # Tick the current taxi leg ends
    respray_count: int = 0          # Times THIS job's holdover expired (not times re-sprayed)
    fluid_i: float = 0.0       # Cumulative gallons, survives a respray
    fluid_iv: float = 0.0
    released_at: int | None = None  # Tick the ramp pushed it OFF THE GATE, for metrics.
                                    # This, not departed_at, is what sched_dep is
                                    # comparable to.
    departed_at: int | None = None  # Tick of wheels-up, for metrics
    needs_deice: bool = True        # False only when the environment is configured to
                                    # model clear-weather departures (EnvConfig
                                    # require_deice_always=False) AND it was not
                                    # precipitating while this aircraft waited.
                                    # Such an aircraft reaches TREATED without a crew,
                                    # consumes no fluid, and has no holdover clock.

    # Metrics only. Nothing in the dynamics reads these.
    first_assigned_at: int | None = None   # Tick a crew FIRST committed to this aircraft.
    hot_at_departure: float | None = None  # Holdover left at wheels-up.
    cancelled_from: JobStatus | None = None  # Status it held when the horizon cancelled
                                             # it, which is the reason it never left.
@dataclass
class Crew:
    id: int
    at_gate: int            # Internal gate index; C.DEPOT_GATE while refilling
    tank_i: float           # Gallons of Type I on board
    tank_iv: float          # Gallons of Type IV on board

    phase: CrewPhase = CrewPhase.IDLE
    busy_until: int | None = None   # Tick the current phase ends
    serving: int | None = None      # Job id being worked, else None
    regime: int | None = None       # Regime chosen for the job in progress
    # oos_until folded into busy_until

    # Cumulative, per crew.
    n_refills: int = 0              # Depot trips started
    n_breakdowns: int = 0           # Times this crew went out of service
    n_collisions: int = 0           # Ticks this crew LOST an aircraft another crew claimed first
    n_invalid_actions: int = 0      # Non-WAIT actions from an IDLE crew.
    idle_with_work_ticks: int = 0   # Ticks this crew stayed IDLE after actions were applied
                                    # while a legal spray was still sitting in its pool

@dataclass
class EnvState:
    t: int                              # Current tick, 0 .. horizon
    jobs: list[Job]                     # ALL jobs, not just the visible ones
    crews: list[Crew]                   # The 2 crew agents
    cfg: str                            # "05/23" or "14/32", never changes mid-episode
    episode_id: int                     # Row from episode_index.parquet
    start_min: int                      # Window start, minutes since midnight (render/debug)
    wx_trace: list[dict]                # One {intensity, oat_f, ...} per hour of the window
    rng: np.random.Generator            # THE generator. Not a seed.
    seed: int                           # Recorded for reproducibility only
    queue: list[int] = field(default_factory=list)  # Job ids, front first
    taxi_by_gate: dict[int, int] = field(default_factory=dict)  # Taxi times by gate for the environment, attached by reset()
                                                                # An empty table makes every lookup fall back to TAXI_FLOOR_DEFAULT
    next_takeoff: int = 0               # Earliest tick the front of the queue may go
    horizon: int = C.HORIZON
    weather_impacts_runway: bool = False
    runway_closed_until: int = 0    # Tick the runway reopens; <= t means open
    snow_since_plow: float = 0.0    # Accumulation since the last plow
    # Pad-mode additions
    deice_mode: str = "gate"            # gate | pad deicing mode
    pad_setup: int = 0                  # Pad-mode only: Crew positioning at a bay (replaces gate-to-gate travel)
    pad_to_runway: int = 0              # Pad-mode only: Pad to runway travel time.
    pad_detour: int = 0                 # Pad-mode only: Extra taxi for entering/leaving a bay.


    # Cummulative
    n_expiries: int = 0                 # Holdover failures; always == sum(job.respray_count)
    n_departed: int = 0                 # Successful departures so far
    n_resprays: int = 0                 # Treatments actually STARTED on an already-treated job.
    n_closures: int = 0             # Runway shutdowns for snow removal
                                        # Differs from n_expiries: a job that expires at t=350
                                        # and is never re-treated is 1 expiry, 0 resprays.

    # Where each expiry happened; sum to n_expiries.
    n_expiries_gate: int = 0            # Expired while TREATED.
    n_expiries_taxi: int = 0            # Expired while PUSHED
    n_expiries_queue: int = 0           # Expired while IN_QUEUE
    n_ramp_invalid: int = 0             # Ramp released an aircraft its holdover could not carry to the runway

    # Derived properties for the environment
    @property
    def weather(self) -> dict:
        # Current hour's weather record.
        hour = min(self.t // C.MINUTES_PER_HOUR, len(self.wx_trace) - 1)
        return self.wx_trace[hour]

    @property
    def intensity(self) -> int:
        return self.weather["intensity"]

    @property
    def oat_f(self) -> float:
        return self.weather["oat_f"]

    def jobs_with_status(self, *statuses: JobStatus) -> list[Job]:
        return [j for j in self.jobs if j.status in statuses]

    @property
    def n_cancelled(self) -> int:
        return sum(1 for j in self.jobs if j.status == JobStatus.CANCELLED)

    # VALIDATION
    # Two tiers, because they answer different questions:
    #   STRUCTURAL -- true of ANY state this class can legally hold.
    #   EPISODE -- true only of a state produced by reset() from a row of
    #     episode_index.
    # violations() collects rather than raising
    # check_invariants() is the assert-style wrapper for rollout tests.

    def violations(self, scope: str = "all") -> list[str]:
        v = []
        if scope in ("structural", "all"):
            v += self._structural_violations()
        if scope in ("episode", "all"):
            v += self._episode_violations()
        return v

    def check_invariants(self, scope: str = "all") -> None:
        v = self.violations(scope)
        if v:
            raise AssertionError(
                f"{len(v)} invariant violation(s) at t={self.t}:\n" + "\n".join(v)
            )

    def _structural_violations(self) -> list[str]:
        v = []
        if self.deice_mode not in ("gate", "pad"):
            v.append(f"deice_mode={self.deice_mode!r} is not 'gate' or 'pad'")
        if not (0 <= self.t <= self.horizon):
            v.append(f"t={self.t} outside valid time range")
        if not (0 <= self.start_min <= C.MINUTES_PER_DAY):
            v.append(f"start_min={self.start_min} is not a minute of the day")
        if self.cfg not in C.RUNWAY_CFGS:
            v.append(f"cfg={self.cfg} not in {C.RUNWAY_CFGS}")

        if not self.wx_trace:
            v.append("wx_trace is empty")
        for h, w in enumerate(self.wx_trace):
            i = w.get("intensity")
            if i is None or not (0 <= i < C.N_INTENSITY_STATES):
                v.append(f"wx_trace[{h}] intensity={i} invalid")
            o = w.get("oat_f")
            if o is None or not (C.OAT_MIN_F <= o <= C.OAT_MAX_F):
                v.append(f"wx_trace[{h}] oat_f={o} outside [{C.OAT_MIN_F}, {C.OAT_MAX_F}]")

        ids = [j.id for j in self.jobs]
        if len(set(ids)) != len(ids):
            v.append(f"duplicate job ids found in jobs list")
        for pos, j in enumerate(self.jobs):
            if j.id != pos:
                v.append(f"jobs[{pos}].id == {j.id}; id must equal list position")

        crew_ids = [c.id for c in self.crews]
        if len(set(crew_ids)) != len(crew_ids):
            v.append(f"duplicate crew ids: {crew_ids}")
        for pos, c in enumerate(self.crews):
            if c.id != pos:
                v.append(f"crews[{pos}].id == {c.id}; id must equal list position")

        # Job validation
        for j in self.jobs:
            if self.deice_mode == "gate":
                if j.status in (JobStatus.READY_AT_GATE, JobStatus.TO_PAD):
                    v.append(f"job {j.id} status={j.status.name} invalid in gate deicing mode")
            else:
                if j.status == JobStatus.TREATED:
                    v.append(f"job {j.id} status={j.status.name} invalid in pad deicing mode")
                if j.status == JobStatus.READY_AT_GATE and j.released_at is not None:
                    v.append(f"job {j.id} status={j.status.name} has released time {j.released_at} while still at gate")
                if j.status == JobStatus.READY_AT_GATE and self.t < j.ready_at:
                    v.append(f"job {j.id} status={j.status.name} but t < ready_at: t={self.t}, ready_at={j.ready_at}")
                if j.status == JobStatus.AWAITING_DEICE and j.released_at is None:
                    v.append(f"job {j.id} status={j.status.name} in pad mode has no release time but has left its gate")

            if j.size not in (C.SIZE_REGIONAL, C.SIZE_NARROWBODY):
                v.append(f"job {j.id} size={j.size} invalid")
            if not (0 <= j.gate < C.N_GATES):
                v.append(f"job {j.id} gate={j.gate} outside [0, {C.N_GATES})")
            if j.ready_at > j.sched_dep:
                v.append(f"job {j.id} ready_at={j.ready_at} is after sched_dep={j.sched_dep}")
            if j.respray_count < 0:
                v.append(f"job {j.id} respray_count is negative")
            if j.fluid_i < 0 or j.fluid_iv < 0:
                v.append(f"job {j.id} has negative cumulative fluid")
            if not j.needs_deice and (j.fluid_i or j.fluid_iv):
                v.append(f"job {j.id} needed no de-icing but consumed fluid")

            sprayed = j.status in HOT_TICKING_STATUSES
            if sprayed:
                if j.hot_remaining < 0:
                    v.append(f"job {j.id} hot_remaining={j.hot_remaining} negative")
                # An aircraft that never needed de-icing is ramp-visible without a
                # regime, so it is exempt from this one check and nothing else.
                if j.regime_used is None and j.needs_deice:
                    v.append(f"job {j.id} is {j.status.name} with no regime_used")
                if j.regime_used is not None and not j.needs_deice:
                    v.append(f"job {j.id} was sprayed but is marked as not needing de-icing")
            elif j.status not in TERMINAL_STATUSES and j.hot_remaining != 0:
                v.append(f"job {j.id} is {j.status.name} but hot_remaining={j.hot_remaining}")

            if j.regime_used is not None and j.regime_used not in (C.REGIME_TYPE_I, C.REGIME_TYPE_I_IV):
                v.append(f"job {j.id} regime_used={j.regime_used} invalid")

            if j.status == JobStatus.CANCELLED and self.t < self.horizon:
                v.append(f"job {j.id} CANCELLED at t={self.t}, before the horizon {self.horizon}")

            if j.status == JobStatus.BOARDING and self.t >= j.ready_at:
                v.append(f"job {j.id} still BOARDING at t={self.t} but ready_at={j.ready_at}")
            if j.status == JobStatus.IN_SERVICE and j.served_by is None:
                v.append(f"job {j.id} IN_SERVICE with served_by=None")
            if j.status != JobStatus.IN_SERVICE and j.served_by is not None:
                v.append(f"job {j.id} is {j.status.name} but served_by={j.served_by}")
            if j.status in TAXIING_STATUSES:
                if j.pushed_until is None:
                    v.append(f"job {j.id} {j.status.name} with no taxi timer")
                elif j.pushed_until < self.t:
                    v.append(f"job {j.id} {j.status.name} but taxi timer {j.pushed_until} already passed t={self.t}")
                if j.released_at is None:
                    v.append(f"job {j.id} {j.status.name} but never released")
            elif j.pushed_until is not None:
                v.append(f"job {j.id} is {j.status.name} but has taxi timer {j.pushed_until}")
            if j.status == JobStatus.DEPARTED:
                if j.departed_at is None:
                    v.append(f"job {j.id} DEPARTED with no departed_at")
                elif j.departed_at > self.t:
                    v.append(f"job {j.id} departed_at={j.departed_at} is in the future (t={self.t})")
            if j.status != JobStatus.DEPARTED and j.departed_at is not None:
                v.append(f"job {j.id} is {j.status.name} but has departed_at set")
            # released_at survives an expiry (the aircraft really did push once),
            # so the only rules are that it is in the past and precedes wheels-up.
            if j.released_at is not None:
                if j.released_at > self.t:
                    v.append(f"job {j.id} released_at={j.released_at} is in the future (t={self.t})")
                if j.departed_at is not None and j.released_at > j.departed_at:
                    v.append(f"job {j.id} released_at={j.released_at} is after "
                             f"departed_at={j.departed_at}")
            if j.status == JobStatus.DEPARTED and j.released_at is None:
                v.append(f"job {j.id} DEPARTED without ever being released from the gate")

            # Metric fields.
            if j.first_assigned_at is not None:
                if not (j.ready_at <= j.first_assigned_at <= self.t):
                    v.append(f"job {j.id} first_assigned_at={j.first_assigned_at} outside "
                             f"[ready_at={j.ready_at}, t={self.t}]")
            elif j.status == JobStatus.IN_SERVICE or j.regime_used is not None:
                v.append(f"job {j.id} is {j.status.name} with a regime or a crew "
                         f"but first_assigned_at is None")
            if j.hot_at_departure is not None:
                if j.status != JobStatus.DEPARTED:
                    v.append(f"job {j.id} is {j.status.name} but has hot_at_departure set")
                if j.hot_at_departure < 0:
                    v.append(f"job {j.id} hot_at_departure={j.hot_at_departure} negative")
            elif j.status == JobStatus.DEPARTED and j.regime_used is not None:
                v.append(f"job {j.id} departed sprayed but hot_at_departure is None")
            if (j.cancelled_from is not None) != (j.status == JobStatus.CANCELLED):
                v.append(f"job {j.id} is {j.status.name} but cancelled_from={j.cancelled_from}")
            if j.cancelled_from in TERMINAL_STATUSES:
                v.append(f"job {j.id} cancelled_from={j.cancelled_from.name} is terminal")

        # Crew validation
        for c in self.crews:
            if self.deice_mode == "pad":
                if c.at_gate != C.DEPOT_GATE:
                    v.append(f"crew {c.id} at_gate={c.at_gate} in pad mode; DEPOT_GATE={C.DEPOT_GATE}")
            if not (0 <= c.tank_i <= C.TANK_I_MAX):
                v.append(f"crew {c.id} tank_i={c.tank_i} outside [0, {C.TANK_I_MAX}]")
            if not (0 <= c.tank_iv <= C.TANK_IV_MAX):
                v.append(f"crew {c.id} tank_iv={c.tank_iv} outside [0, {C.TANK_IV_MAX}]")
            if not (0 <= c.at_gate < C.N_GATES):
                v.append(f"crew {c.id} at_gate={c.at_gate} outside [0, {C.N_GATES})")

            if c.phase == CrewPhase.IDLE:
                if c.serving is not None:
                    v.append(f"idle crew {c.id} still has serving={c.serving}")
                if c.busy_until is not None:
                    v.append(f"idle crew {c.id} still has busy_until={c.busy_until}")
                if c.regime is not None:
                    v.append(f"idle crew {c.id} still has regime set")
            else:
                if c.busy_until is None:
                    v.append(f"crew {c.id} is {c.phase.name} with no busy_until")
                elif c.busy_until < self.t:
                    # A timer in the past means the tick handler missed it.
                    v.append(f"crew {c.id} busy_until={c.busy_until} already passed t={self.t}")

            if c.phase == CrewPhase.SPRAYING:
                if c.serving is None:
                    v.append(f"crew {c.id} SPRAYING with nothing to serve")
                if c.regime is None:
                    v.append(f"crew {c.id} SPRAYING with no regime chosen")
            if c.phase == CrewPhase.REFILLING and c.at_gate != C.DEPOT_GATE:
                v.append(f"crew {c.id} REFILLING but at gate {c.at_gate}, not depot {C.DEPOT_GATE}")

            # Each counter moves at most once per crew per tick.
            for n, label in ((c.n_refills, "n_refills"), (c.n_breakdowns, "n_breakdowns"),
                             (c.n_collisions + c.n_invalid_actions, "n_collisions + n_invalid_actions"),
                             (c.idle_with_work_ticks, "idle_with_work_ticks")):
                if not (0 <= n <= self.t):
                    v.append(f"crew {c.id} {label}={n} outside [0, t={self.t}]")

        # Check that crew and job lists agree with each other
        for c in self.crews:
            if c.serving is None:
                continue
            if not (0 <= c.serving < len(self.jobs)):
                v.append(f"crew {c.id} serving={c.serving} is not a job id")
                continue
            j = self.jobs[c.serving]
            if j.served_by != c.id:
                v.append(f"crew {c.id} serves job {j.id}, but that job says served_by={j.served_by}")
            if j.status != JobStatus.IN_SERVICE:
                v.append(f"crew {c.id} serves job {j.id}, but that job is {j.status.name}")

        for j in self.jobs:
            if j.served_by is None:
                continue
            if not (0 <= j.served_by < len(self.crews)):
                v.append(f"job {j.id} served_by={j.served_by} is not a crew id")
                continue
            if self.crews[j.served_by].serving != j.id:
                v.append(f"job {j.id} claims crew {j.served_by}, which is serving "
                    f"{self.crews[j.served_by].serving}")

        served = [j.served_by for j in self.jobs if j.served_by is not None]
        if len(served) != len(set(served)):
            v.append("a crew is serving more than one job at once")

        # Runway queue validation
        if len(set(self.queue)) != len(self.queue):
            v.append(f"duplicate job in runway queue: {self.queue}")
        for jid in self.queue:
            if not (0 <= jid < len(self.jobs)):
                v.append(f"queue holds {jid}, which is not a job id")
            elif self.jobs[jid].status != JobStatus.IN_QUEUE:
                v.append(f"job {jid} is in the queue but status is {self.jobs[jid].status.name}")
        in_queue_status = {j.id for j in self.jobs if j.status == JobStatus.IN_QUEUE}
        missing = in_queue_status - set(self.queue)
        if missing:
            v.append(f"jobs {sorted(missing)} have status IN_QUEUE but are not in state.queue")
        if self.next_takeoff < 0:
            v.append(f"next_takeoff={self.next_takeoff} is negative")

        # Check that accumulative counters agree with the environment they satisfy
        n_dep = sum(1 for j in self.jobs if j.status == JobStatus.DEPARTED)
        if self.n_departed != n_dep:
            v.append(f"n_departed={self.n_departed} but {n_dep} jobs are DEPARTED")
        n_exp = sum(j.respray_count for j in self.jobs)
        if self.n_expiries != n_exp:
            v.append(f"n_expiries={self.n_expiries} but job respray_counts sum to {n_exp}")
        if self.n_resprays > self.n_expiries:
            v.append(f"n_resprays={self.n_resprays} exceeds n_expiries={self.n_expiries}")
        n_split = self.n_expiries_gate + self.n_expiries_taxi + self.n_expiries_queue
        if n_split != self.n_expiries:
            v.append(f"expiries by location sum to {n_split} but n_expiries={self.n_expiries}")
        for n, label in ((self.n_expiries_gate, "n_expiries_gate"),
                         (self.n_expiries_taxi, "n_expiries_taxi"),
                         (self.n_expiries_queue, "n_expiries_queue")):
            if n < 0:
                v.append(f"{label} is negative")
        if not (0 <= self.n_ramp_invalid <= self.t):
            v.append(f"n_ramp_invalid={self.n_ramp_invalid} outside [0, t={self.t}]")
        for n, label in ((self.n_departed, "n_departed"),
                         (self.n_expiries, "n_expiries"),
                         (self.n_resprays, "n_resprays")):
            if n < 0:
                v.append(f"{label} is negative")

        return v

    # Only need to hold for states generated by reset() from a real index row.
    def _episode_violations(self) -> list[str]:
        v = []
        if not (C.N_JOBS_MIN <= len(self.jobs) <= C.N_JOBS_MAX):
            v.append(f"{len(self.jobs)} jobs, outside [{C.N_JOBS_MIN}, {C.N_JOBS_MAX}]")
        if len(self.crews) < 1:
            v.append("no crews")
        if len(self.wx_trace) != self.horizon // C.MINUTES_PER_HOUR:
            v.append(f"wx_trace has {len(self.wx_trace)} hours, expected {self.horizon // C.MINUTES_PER_HOUR}")
        return v

    # Pretty-Print Default
    def __str__(self):
        out = ""
        out += f"EnvironmentState with episode_id {self.episode_id} at time {self.t}:\n"
        out += f"Runway Config: {self.cfg}\n"
        out += f"Starting time: {self.start_min} minutes since midnight.\n"
        out +="\n"
        out += "=" * 75 + '\n'
        out += f"Weather Trace: \n"
        for h in range(len(self.wx_trace)):
            curr = self.wx_trace[h]
            out += f"Hour {h}; Temperature {curr["oat_f"]} degrees F; Intensity: {C.INTENSITY_NAMES[curr["intensity"]]}.\n"
        out += "\n"
        out += "=" * 75 + '\n'
        out += f"Jobs \n"
        for j in self.jobs:
            out += f"Job ID: {j.id}\n"
            out += f"Gate: {j.gate} (index); {C.GATE_LABELS[j.gate]} (real)\n"
            out += f"Size: Regional\n" if j.size == C.SIZE_REGIONAL else f"Size: Narrowbody\n"
            out += f"Scheduled Departure: {j.sched_dep} minutes after episode begins\n"
            out += f"Ready At: {j.ready_at} minutes after episode begins\n"
            out += "Has down-line\n" if j.has_downline else "Has no down-line\n"
            out += f"Job Status: {j.status.name}\n"
            out += f"HOT Remaining: {j.hot_remaining}\n"
            if j.regime_used is not None:
                out += f"Regime Used: Type I\n" if j.regime_used == C.REGIME_TYPE_I else f"Regime Used: Type I + IV\n"
            out += f"Served by {j.served_by}\n" if j.served_by is not None else ""
            out += f"Pushed until (taxiing): {j.pushed_until}\n" if j.pushed_until is not None else ""
            out += f"Respray Count: {j.respray_count}\n"
            out += f"Total fluid I: {j.fluid_i} gallons\n"
            out += f"Total fluid IV: {j.fluid_iv} gallons\n"
            out += f"Released from gate at {j.released_at}\n" if j.released_at is not None else ""
            out += f"Departed at {j.departed_at}\n" if j.departed_at is not None else ""
            out += "\n"

        out += f"Runway Queue: {self.queue}\n"
        out += "\n"
        out += "=" * 75 + '\n'
        for c in self.crews:
            out += f"Crew ID: {c.id}\n"
            out += f"Crew at gate: {c.at_gate} (index); {C.GATE_LABELS[c.at_gate]} (real)\n"
            out += f"Tank I Level: {c.tank_i} gallons\n"
            out += f"Tank IV Level: {c.tank_iv} gallons\n"
            out += f"Phase: {c.phase.name}\n"
            out += f"Busy until: {c.busy_until}\n" if c.busy_until is not None else ""
            out += f"Serving: {c.serving}\n" if c.serving is not None else ""
            if c.regime is not None:
                out += "Chosen regime: Type I\n" if c.regime == C.REGIME_TYPE_I else "Chosen regime: Type I + IV\n"
            out += "\n"

        return out

# Custom Metrics
# sched_dep comes from CRS_DEP_TIME, which is the scheduled GATE departure
# (pushback), NOT wheels-up.

# Ticks late off the gate: actual pushback against scheduled pushback.
# Negative means it pushed early. None if the aircraft never left the gate.
def gate_delay(job) -> int | None:
    if job.released_at is None:
        return None
    return job.released_at - job.sched_dep

# Ticks late into the air, against an on-time pushback plus this gate's
# taxi floor. None if it never departed.
def wheels_up_delay(job, taxi_by_gate: dict[int, int] | None = None) -> int | None:
    if job.departed_at is None:
        return None
    floor = C.TAXI_FLOOR_DEFAULT
    if taxi_by_gate is not None:
        floor = taxi_by_gate.get(job.gate, C.TAXI_FLOOR_DEFAULT)
    return job.departed_at - (job.sched_dep + floor)