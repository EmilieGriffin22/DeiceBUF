import sys
from pathlib import Path
import csv

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, for constants.py
import constants as C

##load the hot table and read its contents
def load_hot(path=C.HOT_TABLE_PATH):
    rows=[]
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append((
                int(r["regime"]),
                int(r["intensity"]),
                float(r["oat_low"]),
                float(r["oat_high"]),
                int(r["hot_low"]),
                int(r["hot_high"]),
            ))
    return rows

#finds the hot range
#none is for intensity 0 as there are no values in FAA guidelines
# the mask must forbid spraying at intensity 4 as nothing is valid when there is heavy snow
def hot_range(rows,regime,intensity,oat_f):
    for r, i, o_l, o_h, hot_l, hot_h in rows:
        if r== regime and i== intensity and o_l <= oat_f < o_h:
            return (hot_l,hot_h)
    return None