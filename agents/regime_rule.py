# Shared fluid choice for the heuristic baselines.
#   Use Type I predicted HOT >= time from end of
#   the spray to wheels-up, plus safety buffer. Otherwise use Type I + IV.
#   Time to cover = taxi + runway queue (time_to_wheels_up), as budget starts when the spray FINISHES
#   Uses the weather NOW only as agents do.

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "envs"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import constants as C
import observations as OBS

# Ticks of holdover to spare.
REGIME_RULE_BUFFER = 2

def choose_regime(env, state, job, buffer: float = REGIME_RULE_BUFFER) -> int:
    # Only one regime available
    if env.cfg.n_regimes == 1:
        return C.REGIME_TYPE_I
    hot_i = OBS.predicted_hot(state.intensity, state.oat_f, C.REGIME_TYPE_I) # Current state intensity/OATF only
    if hot_i >= OBS.time_to_wheels_up(state, job) + buffer:
        return C.REGIME_TYPE_I
    return C.REGIME_TYPE_I_IV


def spray_ticks(job, regime: int) -> int:
    return C.SPRAY_I[job.size] + (C.SPRAY_IV[job.size] if regime == C.REGIME_TYPE_I_IV else 0)