# Reward function for DeiceBUF.
#
# FIXES FROM ORIGINAL
#   A cost that happens ONCE is charged from a TRANSITION.
#   Only time-unit accuring costs come from a SCAN of state.
#
# EVERYTHING IS SHARED
#   One scalar, handed to every agent.

import sys
from dataclasses import dataclass, fields
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import constants as C
from state import EnvState, Job, JobStatus, gate_delay, wheels_up_delay

@dataclass(frozen=True)
class RewardWeights:
    # Outcome-Based Rewards
    departure: float = 100.0        # Per aircraft that takes-off (wheels-up)
    cancellation: float = -200.0    # Per aircraft still on the ground at the horizon
    expiry: float = -40.0           # Per holdover failure

    # Rates
    # delay_per_min and delay_cap MUST satisfy departure - delay_cap  >  cancellation
    delay_per_min: float = -1.0     # Per minute late, on the clock delay_clock picks
    fluid_per_gal: float = -0.02    # Tiebreaker against needless resprays
    waiting_per_tick: float = -0.05 # Per aircraft sitting in the de-icing pool, per tick

    # Diagnosis knobs
    # delay_cap is not tuning, it is what makes the ordering above.
    # set past 250 ticks, which no real episode reaches.
    delay_cap: float | None = 250.0
    credit_early: bool = True       # False: an early pushback scores 0 rather than positive

    # Which delay the delay term charges: Chnage needed due to pad mode essentially always being able to leave the gate 'on time'
    #   "wheels_up" (default): departed_at - (sched_dep + gate taxi floor). The same clock
    #               in gate and pad mode, so rewards compare across modes.
    #   "gate":     released_at - sched_dep (pushback). NOT comparable across modes: in pad
    #               mode every aircraft pushes at ready_at, before it is de-iced.
    delay_clock: str = "wheels_up"

    def __post_init__(self):
        if self.delay_clock not in ("wheels_up", "gate"):
            raise ValueError(f"delay_clock={self.delay_clock}; must be 'wheels_up' or 'gate'")

    def scaled(self, k: float) -> "RewardWeights":
        # Every weight multiplied by k for checking magnitude sensitivity.
        # Skips over booleans like credit_early
        return RewardWeights(**{f.name: (getattr(self, f.name) * k
                                         if isinstance(getattr(self, f.name), (int, float))
                                         and not isinstance(getattr(self, f.name), bool)
                                         else getattr(self, f.name))
                                for f in fields(self)})


# Un-scaled reward weights
DEFAULT = RewardWeights()

@dataclass
class RewardTerms:
    # One episode's or one tick's reward, split by source for debugging.
    departure: float = 0.0
    delay: float = 0.0
    cancellation: float = 0.0
    expiry: float = 0.0
    fluid: float = 0.0
    waiting: float = 0.0

    # Sum all rewards
    @property
    def total(self) -> float:
        return (self.departure + self.delay + self.cancellation
                + self.expiry + self.fluid + self.waiting)

    # Add two reward terms accross steps/episodes
    def __add__(self, other: "RewardTerms") -> "RewardTerms":
        return RewardTerms(**{f.name: getattr(self, f.name) + getattr(other, f.name)
                              for f in fields(self)})

    # Return as dictionary, prefix can be agent name, step number, episode id, etc
    def as_dict(self, prefix: str = "") -> dict[str, float]:
        out = {f"{prefix}{f.name}": float(getattr(self, f.name)) for f in fields(self)}
        out[f"{prefix}total"] = float(self.total)
        return out


def _delay_charge(job: Job, w: RewardWeights, taxi_by_gate: dict[int, int]) -> float:
    if w.delay_clock == "wheels_up":
        d = wheels_up_delay(job, taxi_by_gate)   # departed_at - (sched_dep + taxi floor)
    else:
        d = gate_delay(job)                      # released_at - sched_dep
    if d is None: # do not charge for no delay
        return 0.0
    if d < 0 and not w.credit_early: # if disabled do not reward early flights
        d = 0
    charge = w.delay_per_min * d
    if w.delay_cap is not None and charge < -abs(w.delay_cap):  # if delay would be worse than the cap
        charge = -abs(w.delay_cap)
    return float(charge)

def step_terms(prev, s: EnvState, w: RewardWeights = DEFAULT) -> RewardTerms:
    # The reward for the transition prev -> s, split by term.
    # Prev is (status, respray_count, fluid_i, fluid_iv)
    t = RewardTerms()

    for before, now in zip(prev, s.jobs):
        # Departed this tick
        if now.status == JobStatus.DEPARTED and before.status != JobStatus.DEPARTED:
            t.departure += w.departure # Reward departure
            t.delay += _delay_charge(now, w, s.taxi_by_gate) # Subtract delay

        # Cancelled this tick. The env cancels everything left at the horizon.
        if now.status == JobStatus.CANCELLED and before.status != JobStatus.CANCELLED:
            t.cancellation += w.cancellation

        # Holdover ran out this tick.
        if now.respray_count > before.respray_count:
            t.expiry += w.expiry * (now.respray_count - before.respray_count)

        # Fluid actually put on the aircraft this tick.
        gallons = (now.fluid_i + now.fluid_iv) - (before.fluid_i + before.fluid_iv)
        if gallons:
            t.fluid += w.fluid_per_gal * gallons

    # Per-tick term: aircraft sitting in the pool
    waiting = sum(1 for j in s.jobs if j.status == JobStatus.AWAITING_DEICE)
    t.waiting += w.waiting_per_tick * waiting

    return t


def step_reward(prev, s: EnvState, w: RewardWeights = DEFAULT) -> float:
    # The scalar every agent receives.
    return step_terms(prev, s, w).total