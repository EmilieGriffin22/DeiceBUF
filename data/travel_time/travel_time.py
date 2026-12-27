import sys
from pathlib import Path
import csv
import math

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, for constants.py
import constants as C

##load the distance csv and read its contents
# NOTE: gate_distance.csv is stored in PHYSICAL WALK ORDER around the terminal
# (1..26 up one side, then 25..9 back down), which is NOT the canonical
# C.GATE_LABELS order used everywhere else.
# Return positions REINDEXED into C.GATE_LABELS order
def load_distance(path=C.GATE_DISTANCE_PATH):
    by_label = {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            by_label[str(r["gate_label"]).strip()] = float(r["position"])

    missing = [g for g in C.GATE_LABELS if g not in by_label]
    if missing:
        raise ValueError(f"{path.name} is missing gates {missing}")

    labels = list(C.GATE_LABELS)                       # canonical order
    positions = [by_label[g] for g in labels]
    return labels, positions


# Travel time in ticks between every pair of gates, indexed by internal gate index
def travel_time_matrix(positions):
    truck_speed_ftpmin = C.TRUCK_SPEED_MPH * C.FT_PER_MIN_PER_MPH
    matrix = np.zeros((len(positions), len(positions)), dtype=int)

    for i in range(len(positions)):
        for j in range(len(positions)):
            if i == j:
                continue #diagonal, same gate so doesnt need to move
            else:
                dist = abs(positions[i] - positions[j]) #distance between each gates
                time_taken = dist / truck_speed_ftpmin #time taken for truck to move between gates
                time_taken += C.OVERHEAD_MOVE_MIN
                matrix[i, j] = math.ceil(time_taken) #following 1 tick per min, ensures time is an int
    return matrix

if "__main__" == __name__:
    labels, positions = load_distance()
    print("gates", labels)
    print(travel_time_matrix(positions))