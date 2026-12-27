# Observation encoders for the crew and ramp agents.
# Turns an EnvState into a fixed-size float32 vector in [0, 1].

# NORMALISATION
# Everything lands in [0, 1]. Quantities that can be NEGATIVE and whose sign
# is the decision use _normalize_signed, which puts zero at 0.5

import sys
from functools import lru_cache # https://docs.python.org/3/library/functools.html
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))                           # constants
sys.path.insert(0, str(ROOT / "data" / "hot_table"))    # hot_table
sys.path.insert(0, str(ROOT / "data" / "travel_time"))  # travel_time

import constants as C
from state import CrewPhase, EnvState, Job, JobStatus

# For reference, assign names ot slots
def _slot_names(prefix: str, feats: tuple[str, ...]) -> list[str]:
    ret = []
    for i in range (C.OBS_SLOTS):
        for f in feats:
            ret.append(f"{prefix}{i}_{f}")
    return ret


CREW_SLOT_FEATS = ("slack", "travel", "size", "is_real")
RAMP_SLOT_FEATS = ("hot_rem", "time_to_wo", "margin", "has_downline", "is_real")

CREW_FEATURES: list[str] = (
    ["self_gate", "self_tank_i", "self_tank_iv", "self_busy", "self_busy_rem", "self_oos_rem"]
    + [f"wx_intensity_{i}" for i in range(C.N_INTENSITY_STATES)]
    + ["wx_hot_if_type_i", "wx_hot_if_type_i_iv"]
    + _slot_names("job", CREW_SLOT_FEATS)
    + ["ctx_n_waiting", "ctx_queue_depth"]
)

RAMP_FEATURES: list[str] = (
    _slot_names("job", RAMP_SLOT_FEATS)
    + [f"wx_intensity_{i}" for i in range(C.N_INTENSITY_STATES)]
    + ["ctx_queue_depth", "ctx_n_treated", "ctx_n_awaiting",
       "ctx_crews_busy", "ctx_mins_to_slot"]
)

# Scaling/Normalization

# Non-negative quantity to [0,1] (e.g. sign does not matter here)
def _normalize(val: float, max_val: float) -> float:
    if max_val <= 0:
        return 0.0
    return float(np.clip(val / max_val, 0.0, 1.0))

# A signed quanitity to [0,1] placing 0 at 0.5 to preserve the meaning of the sign.
# Hold-over margin can be negative in the raw space, and a negative time denotes expiry.
# Therefore, it must be preserved.
def _normalize_signed(val: float, scale: float) -> float:
    if scale <= 0:
        return 0.5
    return float(np.clip((val + scale) / (2.0 * scale), 0.0, 1.0))


# Longest timer a WORKING crew can carry, in ticks.
@lru_cache(maxsize=1)
def _busy_scale() -> float:
    travel_max = _travel_matrix()[1]
    spray_max = max(C.SPRAY_I.values()) + max(C.SPRAY_IV.values())
    return float(max(travel_max, spray_max, C.REFILL_TIME))

# Longest time from release to wheels-up, in ticks.
@lru_cache(maxsize=None)
def _ttwu_scale(max_sep: int) -> float:
    return float(C.TAXI_FLOOR_DEFAULT + C.N_JOBS_MAX * max_sep)

# Separation between departures right now. The env attaches weather_impacts_runway
# at reset(); a state without it (e.g. the random generator's) gets the constant.
def runway_sep(state) -> int:
    if not state.weather_impacts_runway:
        return C.RUNWAY_SEP
    return int(C.RUNWAY_SEP_BY_INTENSITY.get(state.intensity, C.RUNWAY_SEP))

# Largest separation this episode can have: a FIXED scale for normalising.
def max_runway_sep(state) -> int:
    if not state.weather_impacts_runway:
        return C.RUNWAY_SEP
    return int(max(C.RUNWAY_SEP_BY_INTENSITY.values()))

# Where a slack of exactly zero lands in [0, 1].
SLACK_ZERO = C.SLACK_LATE_SCALE / (C.SLACK_LATE_SCALE + C.BOARDING_TIME)

# Slack -> [0, 1], late below SLACK_ZERO and early above it.
# Uses its own map rather than _normalize_signed: slack cannot exceed
# +BOARDING_TIME (a job joins the pool at sched_dep - BOARDING_TIME), so a
# symmetric scale leaves the top half permanently empty. See constants.

# Every job status, in the order the critic's count features use.
GLOBAL_STATUS_ORDER = (
    JobStatus.BOARDING, JobStatus.READY_AT_GATE, JobStatus.TO_PAD, JobStatus.AWAITING_DEICE,
    JobStatus.IN_SERVICE, JobStatus.TREATED, JobStatus.PUSHED, JobStatus.IN_QUEUE,
    JobStatus.RETURNING, JobStatus.DEPARTED, JobStatus.CANCELLED,
)

# What only the centralized critic sees, NEVER an agent
# where the episode is, how many aircraft sit in each stage,
# whether the runway is plowing, and which de-icing mode this is (pad v. gate)
def get_global_features(state: EnvState) -> np.ndarray:
    counts = {st: 0 for st in GLOBAL_STATUS_ORDER} # Count of status
    for j in state.jobs:
        counts[j.status] += 1
    feats = [_normalize(state.t, state.horizon)] # Normalized time stamp
    feats += [_normalize(counts[st], C.N_JOBS_MAX) for st in GLOBAL_STATUS_ORDER] # Normalized jobs per state
    feats.append(1.0 if state.t < state.runway_closed_until else 0.0) # Is runway closed t/f
    feats.append(1.0 if state.deice_mode == "pad" else 0.0) # is pad mode t/f
    assert len(feats) == C.OBS_GLOBAL_LEN
    return np.asarray(feats, dtype=np.float32)

def _normalize_slack(slack: float) -> float:
    lo, hi = -float(C.SLACK_LATE_SCALE), float(C.BOARDING_TIME)
    return float(np.clip((slack - lo) / (hi - lo), 0.0, 1.0))


# Physical position of each gate along the terminal, normalised to [0, 1].
# NOT the gate inde -- gates close in number are not necessarily phyiscally close.
@lru_cache(maxsize=1)
def _gate_positions():
    import travel_time
    _, positions = travel_time.load_distance()
    span = max(positions) - min(positions)
    lo = min(positions)
    return [(p - lo) / span if span else 0.0 for p in positions]

# Cached since it needs to be used/performed so often
@lru_cache(maxsize=1)
def _hot_rows():
    import hot_table
    return hot_table.load_hot()

# Cached since it needs to be used/performed so often
# Ticks between every gate pair, from the physical terminal layout
@lru_cache(maxsize=1)
def _travel_matrix():
    import travel_time
    _, positions = travel_time.load_distance()
    m = travel_time.travel_time_matrix(positions)
    return m, float(m.max())

# If in padding mode, the crew just needs time pad_setup to prepare for a new job
# Else, they need to travel to the gate to get there.
def travel_ticks(state: EnvState, from_gate, to_gate):
    if state.deice_mode == "pad":
        return state.pad_setup
    else:
        travel, travel_max = _travel_matrix()
        return travel[from_gate, to_gate]

# Ticks of holdover this regime would buy in these conditions.
# Property of the weather, lives in weather block
# intensity 0 --> Report ceiling as HOT doesn't matter when its not snowing
# intensity 4  heavy snow, NO regime is legal -> 0. Mask must forbid spraying here.
# Below LOUT --> same illegality as above.
# The FAA publishes a range; use conservative end of it.
# Can be updated to hot_hi to make solving the environment easier if needed (e.g. gives
# agents more time before expiry).
@lru_cache(maxsize=4096)
def predicted_hot(intensity: int, oat_f: float, regime: int) -> float:
    if intensity == C.INTENSITY_NONE:
        return float(C.HOT_SCALE)
    if intensity == C.INTENSITY_HEAVY:
        return 0.0
    if regime == C.REGIME_TYPE_I_IV and oat_f < C.TYPE_IV_LOUT_F:
        return 0.0

    rng = None
    for r, i, o_lo, o_hi, hot_lo, _hot_hi in _hot_rows():
        if r == regime and i == intensity and o_lo <= oat_f < o_hi:
            rng = hot_lo
            break
    return 0.0 if rng is None else float(rng)

# Returns an observation for the parameter crew in the input state.
def get_crew_observation(state: EnvState, crew_id: int) -> np.ndarray:
    crew = state.crews[crew_id]
    t = state.t
    obs: list[float] = []
    travel_max = _travel_matrix()[1]

    # Self
    obs.append(_gate_positions()[crew.at_gate])          # physical, not index
    obs.append(_normalize(crew.tank_i, C.TANK_I_MAX))
    obs.append(_normalize(crew.tank_iv, C.TANK_IV_MAX))
    obs.append(1.0 if crew.phase != CrewPhase.IDLE else 0.0) # 1 if busy, 0 if not
    busy_rem = max(0, (crew.busy_until or t) - t)
    obs.append(_normalize(busy_rem, _busy_scale()))
    oos_rem = busy_rem if crew.phase == CrewPhase.OUT_OF_SERVICE else 0
    obs.append(_normalize(oos_rem, max(C.OOS_DURATION)))

    # Weather
    intensity, oat = state.intensity, state.oat_f
    obs.extend(1.0 if intensity == i else 0.0 for i in range(C.N_INTENSITY_STATES)) # One hot encoding
    obs.append(_normalize(predicted_hot(intensity, oat, C.REGIME_TYPE_I), C.HOT_SCALE))
    obs.append(_normalize(predicted_hot(intensity, oat, C.REGIME_TYPE_I_IV), C.HOT_SCALE))

    # Waiting jobs
    waiting = [j for j in state.jobs if j.status == JobStatus.AWAITING_DEICE]

    # Sort the waiting jobs and take only OBS_SLOTS
    def sort_key(j: Job):
        # Most urgent first; ties to whichever is closest to drive to.
        # Most urgent defined as whatever has the earliest next departure time
        return (j.sched_dep - t, int(travel_ticks(state, crew.at_gate, j.gate)), j.id)
    waiting.sort(key=sort_key)

    for i in range(C.OBS_SLOTS):
        if i < len(waiting):
            j = waiting[i]
            obs.extend([
                _normalize_slack(j.sched_dep - t),
                _normalize(int(travel_ticks(state, crew.at_gate, j.gate)), travel_max),
                float(j.size),
                1.0, # Marker if this is a real job or a fill-in since there are less than OBS_SLOTS jobs.
            ])
        else:
            obs.extend([0.0] * len(CREW_SLOT_FEATS))

    # Context: Waiting jobs and queued jobs.
    obs.append(_normalize(len(waiting), C.N_JOBS_MAX))
    obs.append(_normalize(len(state.queue), C.N_JOBS_MAX))

    return np.asarray(obs, dtype=np.float32)

# Ticks from release to wheels-up: taxi out, then wait for a slot
# taxi_by_gate is set by reset(); empty means use the default floor
def time_to_wheels_up(state: EnvState, job: Job) -> float:
    if state.deice_mode == "pad":
        return state.pad_to_runway + len(state.queue) * runway_sep(state)
    by_gate = state.taxi_by_gate
    taxi = by_gate.get(job.gate, C.TAXI_FLOOR_DEFAULT) if by_gate else C.TAXI_FLOOR_DEFAULT
    queue_wait = len(state.queue) * runway_sep(state)
    return float(taxi + queue_wait)


def get_ramp_observation(state: EnvState) -> np.ndarray:
    t = state.t
    obs: list[float] = []

    # Treated planes, nearest to expiry first.
    treated = sorted(
        (j for j in state.jobs if j.status == JobStatus.TREATED),
        key=lambda j: (j.hot_remaining, j.id),
    )

    for i in range(C.OBS_SLOTS):
        if i < len(treated):
            j = treated[i]
            ttwu = time_to_wheels_up(state, j)
            obs.extend([
                _normalize(j.hot_remaining, C.HOT_SCALE),
                _normalize(ttwu, _ttwu_scale(max_runway_sep(state))),
                _normalize_signed(j.hot_remaining - ttwu, C.HOT_SCALE),
                1.0 if j.has_downline else 0.0,
                1.0, # is real, as there might not really be a plane in that slot
            ])
        else:
            obs.extend([0.0] * len(RAMP_SLOT_FEATS))

    # Weather
    obs.extend(1.0 if state.intensity == i else 0.0 for i in range(C.N_INTENSITY_STATES))

    # Context
    # mins_to_slot lives here, not in the slots: it is a property of the runway.
    obs.append(_normalize(len(state.queue), C.N_JOBS_MAX))
    obs.append(_normalize(len(treated), C.N_JOBS_MAX))
    obs.append(_normalize(sum(1 for j in state.jobs if j.status == JobStatus.AWAITING_DEICE),
                          C.N_JOBS_MAX))
    obs.append(_normalize(sum(1 for c in state.crews if c.phase != CrewPhase.IDLE),
                          len(state.crews)))
    obs.append(_normalize(max(0, state.next_takeoff - t), max_runway_sep(state)))

    return np.asarray(obs, dtype=np.float32)


# Label a vector for debugging. Prints only the non-zero entries.
def describe(vec: np.ndarray, names: list[str]) -> str:
    return "\n".join(f"  {n:<24} {v:.4f}" for n, v in zip(names, vec) if v != 0.0)


# if __name__ == "__main__":
#     import numpy as _np
#     print(f"crew observation ({C.OBS_CREW_LEN} floats), non-zero entries:")
#     print(describe(get_crew_observation(s, 0), CREW_FEATURES))
#     print(f"\nramp observation ({C.OBS_RAMP_LEN} floats), non-zero entries:")
#     print(describe(get_ramp_observation(s), RAMP_FEATURES))