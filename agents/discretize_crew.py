# Tabular discretization of Crew
import sys
from pathlib import Path
import math

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # constants.py
sys.path.insert(0, str(ROOT / "envs"))  # state.py, observation.py

import constants as C
import observations as O
import numpy as np

DEFAULT_CREW_BUCKETS={
    "gate" :  {"use": False, "n": C.N_GATES}, #n = no of buckets
    "tank_i": {"use": True, "n": 3, "lo": 0, "hi": 675},
    "tank_iv":{"use": True, "n": 3, "lo": 0, "hi": 90},
    "busy" :  {"use": False, "n": 2},
    "busy_rem":{"use":False, "n":3, "lo": 0, "hi":max(C.SPRAY_I.values())+max(C.SPRAY_IV.values())},
    "oos_rem":{"use": False, "n":2, "lo": 0, "hi":max(C.OOS_DURATION)}, 

    "one_hot_intensity": {"use": True, "n": C.N_INTENSITY_STATES},
    "hot_i": {"use": False, "n": 3, "lo": 0, "hi": C.HOT_SCALE},
    "hot_i_iv": {"use": False, "n": 3, "lo": 0, "hi": C.HOT_SCALE},

    "n_slots": 1,
    "slack": {"n": 4, "lo":-165 , "hi":C.BOARDING_TIME},
    "travel": {"n": 2, "lo":6 , "hi":14}, 
    "size": {"n": 2},

    "total_waiting": {"use": True, "n": 3, "lo": 0, "hi": 6},
    "queue": {"use": False, "n": 3, "lo": 0, "hi": 6},
    "closer_slot": {"use": True, "n": C.OBS_SLOTS, "margin": 2},
}  # configurations


# plane at least margin min closer than slot 0, else 0
def closer_slot(obs, margin):
    if obs[INDEX["job0_is_real"]] < 0.5:
        return 0
    t = round(obs[INDEX["job0_travel"]] * TRAVEL_MAX)
    for i in range(1, C.OBS_SLOTS):
        if obs[INDEX[f"job{i}_is_real"]] < 0.5:
            break
        ti = round(obs[INDEX[f"job{i}_travel"]] * TRAVEL_MAX)
        if ti < t - margin:
            return i
    return 0


# Bucketize is used to split lo and hi into n equal width buckets and it returns the bucket that value will be in
def bucketize(value, n_buckets, lo, hi):  # puts values into one of the n_buckets equal-width buckets between lo and hi
    if n_buckets < 1 or hi <= lo:
        raise ValueError(f"change bucket settings:n= {n_buckets}, lo={lo}, hi={hi}")
    width = (hi - lo) / n_buckets  # width of each bucket
    position = (value - lo) / width  # which bucket to place in
    int_val = math.floor(position)
    int_val = np.clip(int_val, 0, n_buckets - 1, out=None)  # keeping the position within the range
    return int(int_val)

# Decorders
INDEX = {name: i for i, name in enumerate(O.CREW_FEATURES)}
_, TRAVEL_MAX = O._travel_matrix()
INTENSITY_INDEX = [INDEX[f"wx_intensity_{i}"] for i in range(C.N_INTENSITY_STATES)]

# dict of real values
def decode_crew(obs):
    gate_int = int(np.argmin(np.abs(np.array(O._gate_positions()) - obs[INDEX["self_gate"]])))
    return {
        "gate": gate_int,
        "tank_i": obs[INDEX["self_tank_i"]] * C.TANK_I_MAX,
        "tank_iv": obs[INDEX["self_tank_iv"]] * C.TANK_IV_MAX,
        "busy": int(obs[INDEX["self_busy"]] > 0.5),  # 0.5 as the value can only be 1 or 0
        "busy_rem": obs[INDEX["self_busy_rem"]] * O._busy_scale(),
        "oos_rem": obs[INDEX["self_oos_rem"]] * max(C.OOS_DURATION),
        "one_hot_intensity": int(np.argmax(obs[INTENSITY_INDEX])),
        "hot_i": obs[INDEX["wx_hot_if_type_i"]] * C.HOT_SCALE,
        "hot_i_iv": obs[INDEX["wx_hot_if_type_i_iv"]] * C.HOT_SCALE,
        "total_waiting": round(obs[INDEX["ctx_n_waiting"]] * C.N_JOBS_MAX),
        "queue": round(obs[INDEX["ctx_queue_depth"]] * C.N_JOBS_MAX),
    }


CATEGORICAL = ("gate", "busy", "one_hot_intensity", "closer_slot")
BUCKET = ("tank_i", "tank_iv", "busy_rem", "oos_rem", "hot_i", "hot_i_iv", "total_waiting", "queue")
EMPTY = -1


# Discretize_crew returns the key which consists of (intensity, closer_slot, tank_i, tank_iv, total_waiting, slot0)
def discretize_crew(obs, config=DEFAULT_CREW_BUCKETS):  # turn 1 crew observation (35 floats) into a tuple of ints
    key = []
    real_val = decode_crew(obs)
    real_val["closer_slot"] = closer_slot(obs, config["closer_slot"]["margin"])

    for item in CATEGORICAL:
        if config[item]["use"]:
            key.append(real_val[item])

    for item in BUCKET:
        c = config[item]
        if c["use"]:
            key.append(bucketize(real_val[item], c["n"], c["lo"], c["hi"]))

    for i in range(config["n_slots"]):
        if obs[INDEX[f"job{i}_is_real"]] < 0.5:
            key.append(EMPTY)
            continue

        x = obs[INDEX[f"job{i}_slack"]]
        lo, hi = -float(C.SLACK_LATE_SCALE), float(C.BOARDING_TIME)
        slack_min = x * (hi - lo) + lo
        travel_min = round(obs[INDEX[f"job{i}_travel"]] * TRAVEL_MAX)
        size = int(round(obs[INDEX[f"job{i}_size"]]))

        s = bucketize(slack_min, config["slack"]["n"], config["slack"]["lo"], config["slack"]["hi"])
        t = bucketize(travel_min, config["travel"]["n"], config["travel"]["lo"], config["travel"]["hi"])
        key.append((s * config["travel"]["n"] + t) * config["size"]["n"] + size)
    return tuple(key)


# crew_state_count returns the size of the state space
# 11475
SLOT_KEY = ("slack", "travel", "size")

def crew_state_count(config=DEFAULT_CREW_BUCKETS):  # total number of possible discrete states
    total = 1
    for item, setting in config.items():
        if item in SLOT_KEY or item == "n_slots":
            continue
        if setting["use"]:  # use is true
            total *= setting["n"]
    one_slot = config["slack"]["n"] * config["travel"]["n"] * config["size"]["n"] + 1  # (1 for empty)
    total *= one_slot ** config["n_slots"]
    return total


if __name__ == "__main__":
    from random_state_generator import random_state

    s = random_state(np.random.default_rng(0), t=200, min_queue=3)
    obs = O.get_crew_observation(s, 0)
    print(decode_crew(obs))
    print("real tank_i:", s.crews[0].tank_i)
    key = discretize_crew(obs)
    print(key, len(key), crew_state_count())
    for i in range(C.OBS_SLOTS):
        if obs[INDEX[f"job{i}_is_real"]] > 0.5:
            print(i, round(obs[INDEX[f"job{i}_travel"]] * TRAVEL_MAX))