# Presets
# EnvConfig.simple() --> One crew, constant weather, one fluid type, no breakdowns.
# EnvvConfig.storms() --> Real weather, still one crew.
# EnvConfig.full() --> Two crews, real weather, everythign one, etc.
# EnvConfig.realistic() --> full(), plus only aircraft in actual precipitation need de-icing.
# Each config can be overridden.

import sys
from dataclasses import dataclass, replace, fields
from pathlib import Path
from rewards import RewardWeights

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import constants as C


@dataclass(frozen=True)
class EnvConfig:
    # Scale: Crew number and horizon length.
    n_crews: int = C.N_CREWS
    horizon: int = C.HORIZON

    # Ticks at the end of the horizon in which no NEW flight is admitted.
    drain: int = C.DRAIN

    # Weather
    # Sets a fixed intensity and/or temperature for an episode.
    fixed_intensity: int | None = None
    fixed_oat_f: float | None = None

    # Mechanics that can be switched on/off
    # Note [!]: Type I holdover is SHORTER THAN THE TAXI at BUF in most intensity/temperature combinations
    #           So almost every aircraft expires before it reaches the runway when IV is disabled.
    enable_type_iv: bool = True
    enable_breakdowns: bool = True   # False: crews never go out of service.
    enable_hot_expiry: bool = True   # False: holdover never runs out. Removes the race.
    enable_refill: bool = True       # False: tanks are bottomless, no depot trips.

    # Is the ramp a LEARNING AGENT or a fixed release valve?
    # False keeps the ramp's BEHAVIOUR -- aircraft are still released, but
    # the decision is fixed rule instead of a trained policy, and
    # agent list becomes crews only.
    ramp_is_agent: bool = False

    # === Weather Impact on Runway ===
    # Departure separation grows with snowfall intensity (2 min clear, 6 heavy).
    weather_impacts_runway: bool = False

    # Snow accumulates and periodically forces a plow, shutting the runway for
    # CLOSURE_DURATION ticks.
    enable_runway_closures: bool = False

    # Does every aircraft need de-icing, or only the ones in actual precipitation?
    # True (default) is the SIMPLIFICATION: a storm window is treated as though
    # every departure needs treatment. False is the real-world rule: an aircraft
    # that sits out its whole wait with no precipitation falling becomes
    # ramp-visible without a crew, consumes no fluid, and has no holdover clock.
    # It still queues for the runway.
    require_deice_always: bool = True

    # Episodes
    # Windows overlap, so two from the same day share aircraft. Split by season
    # or by day, NEVER at random, or the eval set leaks into training.
    seasons: tuple[int, ...] | None = None
    episode_ids: tuple[int, ...] | None = None

    # Runtime
    check_invariants: bool = False   # validate every tick; slow, debugging
    render_mode: str | None = None

    # Track rewards for recreation as they might be tuned
    reward: RewardWeights = RewardWeights()

    # Mode of deicing used, "gate" or "pad"
    deice_mode: str = "gate" # Default to gate, which is what BUF use

    # Pad mode only configuration
    pad_to_runway: int = C.PAD_TO_RUNWAY # Pad to runway travel time.
    pad_detour: int = C.PAD_DETOUR # Extra taxi for entering/leaving a bay
    pad_setup: int = C.PAD_SETUP # Crew positioning at a bay (replaces gate-to-gate travel)

    # Config Validation
    def __post_init__(self):
        if self.n_crews < 1:
            raise ValueError(f"n_crews={self.n_crews}; need at least one")
        if self.fixed_intensity is not None and not (
                0 <= self.fixed_intensity < C.N_INTENSITY_STATES):
            raise ValueError(f"fixed_intensity={self.fixed_intensity} is not an intensity")
        if self.fixed_intensity == C.INTENSITY_HEAVY:
            # Heavy snow has no legal fluid regime at alld.
            raise ValueError(
                "fixed_intensity=HEAVY would make every episode unplayable; "
                "no regime is legal in heavy snow")
        if self.fixed_oat_f is not None and not (C.OAT_MIN_F <= self.fixed_oat_f <= C.OAT_MAX_F):
            raise ValueError(f"fixed_oat_f={self.fixed_oat_f} outside the plausible range")
        if not (0 <= self.drain < self.horizon):
            raise ValueError(f"drain={self.drain} must be in [0, horizon={self.horizon})")
        if self.seasons is not None and self.episode_ids is not None:
            raise ValueError("set seasons or episode_ids, not both")
        if self.deice_mode not in ("pad", "gate"):
            raise ValueError(f"invalid deicing mode provided: {self.deice_mode}; deice_mode must be \"pad\" or \"gate\"")
        if self.deice_mode == "pad" and self.ramp_is_agent:
            raise ValueError(f"pad mode requires ramp_is_agent to be False;")
        if self.deice_mode == "pad" and self.pad_to_runway < 1:
            raise ValueError(f"pad mode requires pad-to-runway travel time to be at least 1; provided {self.pad_to_runway}")
        if self.deice_mode == "pad" and self.pad_setup < 1:
            raise ValueError(f"pad mode requires set-up time to be at least 1; provided {self.pad_setup}")
        if self.deice_mode == "pad" and self.pad_detour < 0:
            raise ValueError(f"pad mode requires detour time to be at least 0; provided {self.pad_detour}")

    # Presets
    @classmethod
    def simple(cls, **overrides) -> "EnvConfig":
        # Two crews, weather pinned to the modal snow hour, no breakdowns
        return cls(**{
            "n_crews": 2,
            "fixed_intensity": C.INTENSITY_VERY_LIGHT,
            "fixed_oat_f": 26.0,
            "enable_breakdowns": False,
            **overrides,
        })

    # Real weather, one crew. Nothing else.
    @classmethod
    def storms(cls, **overrides) -> "EnvConfig":
        return cls(**{"n_crews": 2, "enable_breakdowns": False, **overrides})

    # Everything on, but can be overridden
    @classmethod
    def full(cls, **overrides) -> "EnvConfig":
        return cls(**overrides)

    # Everything on AND the real-world de-icing rule. Not the default anywhere,
    # because switching it changes absolute results.
    @classmethod
    def realistic(cls, **overrides) -> "EnvConfig":
        return cls(**{"require_deice_always": False, **overrides})

    # Everything on AND the runway degrades in snow. The configuration where
    # the ramp agent has a decision worth making.
    @classmethod
    def contended(cls, **overrides) -> "EnvConfig":
        return cls(**{"weather_impacts_runway": True,
                      "enable_runway_closures": True, **overrides})

    # Flights are drawn from the first arrival_window ticks of the episode only.
    @property
    def arrival_window(self) -> int:
        return self.horizon - self.drain

    @property
    def n_regimes(self) -> int:
        return 2 if self.enable_type_iv else 1

    # Number of crew actions available
    # NO-OP, GO_REFILL, then (slot, regime) for every visible job
    @property
    def crew_action_n(self) -> int:
        return 2 + C.OBS_SLOTS * self.n_regimes

    # Number of ramp actions available
    # NO-OP, then release slot i.
    @property
    def ramp_action_n(self) -> int:
        return 1 + C.OBS_SLOTS

    # Flatten to dictionary for reporting
    def to_dict(self) -> dict:
        ret = {}
        for f in fields(self):
            ret[f.name] = getattr(self, f.name)

        return ret

    # Describe the current config
    def describe(self) -> str:
        on = [n for n in ("weather_impacts_runway", "enable_runway_closures")
              if getattr(self, n)]
        off = []
        for n in ("enable_type_iv", "enable_breakdowns",
                           "enable_hot_expiry", "enable_refill"):
            if not getattr(self, n):
                off.append(n)

        wx = "real trace"
        if self.fixed_intensity is not None:
            wx = f"pinned {C.INTENSITY_NAMES[self.fixed_intensity]}"
            if self.fixed_oat_f is not None:
                wx += f" at {self.fixed_oat_f:.0f}F"
        deice = "all aircraft" if self.require_deice_always else "only in precipitation"
        return (f"{self.n_crews} crews {"+ ramp" if self.ramp_is_agent else ""}, "
                f"weather: {wx}, de-ice: {deice}, "
                f"deicing-mode: {self.deice_mode}, "
                f"arrivals: first {self.arrival_window} of {self.horizon} ticks, "
                f"actions: crew {self.crew_action_n} {f"/ ramp {self.ramp_action_n}" if self.ramp_is_agent else ""}"
                + (f", Off flags: {', '.join(off)}" if off else "")
                + (f", runway: {', '.join(on)}" if on else ""))

if __name__ == "__main__":
    for name in ("simple", "storms", "full", "realistic", "contended"):
        print(f"{name + '()':<12} {getattr(EnvConfig, name)().describe()}")