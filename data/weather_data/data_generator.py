
import io
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, for constants.py
import constants as C

# Shared config.
NONE = C.INTENSITY_NONE
VERY_LIGHT = C.INTENSITY_VERY_LIGHT
LIGHT = C.INTENSITY_LIGHT
MODERATE = C.INTENSITY_MODERATE
HEAVY = C.INTENSITY_HEAVY

# METAR PRESENT-WEATHER PARSING  --  "is snow falling?"

# METAR present weather is [intensity][descriptor][precipitation][obscuration],
# Regex based on discussions: https://stackoverflow.com/questions/61439128/regex-for-metar, https://github.com/python-metar/python-metar/blob/main/metar/Metar.py
_HEAD = re.compile(
    r"^(?P<qual>[-+]?)(?P<vc>VC)?(?P<desc>MI|PR|BC|DR|BL|SH|TS|FZ)?(?P<rest>.*)$"
)
_PREC = re.compile(r"DZ|RA|SN|SG|IC|PL|GR|GS|UP")
_OBSC = re.compile(r"BR|FG|FU|VA|DU|SA|HZ|PY")


# https://www.weather.gov/media/wrh/mesowest/metar_decode_key.pdf
# Note: Only considering FAA table columns for Very Light, Light, and Moderate snow for simplicity
# https://www.faa.gov/other_visit/aviation_industry/airline_operators/airline_safety/deicing/FAA-2026-27_Holdover_Tables.pdf
def parse_wxcodes(wx):
    out = {
        "snow_falling": False,
        "qual_ceiling": HEAVY,
        "obscured": False,
        "off_table": False,
    }

    # Bad weather code, mark as none
    if wx is None:
        return out
    text = str(wx).strip()
    if not text or text in {"M", "nan", "None", "<NA>"}:
        return out

    ceilings = []
    for token in text.split():
        m = _HEAD.match(token)
        if not m:
            continue
        qual = m["qual"] or ""
        vc = m["vc"]
        desc = m["desc"]
        rest = m["rest"]

        if _OBSC.search(rest):
            out["obscured"] = True

        precs = set(_PREC.findall(rest))
        if not precs or vc:                       # Nothing falling, skip
            continue

        if desc == "FZ" or (precs & C.OTHER_FROZEN):
            out["off_table"] = True

        if precs & C.SNOW_PREC:
            if desc in C.NOT_FALLING:               # BLSN / DRSN
                continue
            out["snow_falling"] = True
            ceilings.append(C.QUALIFIER_CEILING.get(qual, MODERATE))
            if precs & C.LIQUID_PREC:               # Mixed
                out["off_table"] = True

    if ceilings:
        out["qual_ceiling"] = max(ceilings)
    return out



# Day or night?
# Sunrise, Sunset time source: https://www.timeanddate.com/sun/usa/buffalo
C.CIVIL_TWILIGHT = {
    11: (6.7, 17.5),
    12: (7.1, 17.2),
    1: (7.2, 17.6),
    2: (6.8, 18.2),
    3: (6.7, 19.5),
}
C.FALLBACK_TWILIGHT = (7.0, 18.0)  # outside Nov-Mar.
def is_daylight(ts: pd.Timestamp) -> bool:
    start, end = C.CIVIL_TWILIGHT.get(ts.month, C.FALLBACK_TWILIGHT)
    return start <= (ts.hour + ts.minute / C.MINUTES_PER_HOUR) < end

C.VIS_CUTS = {
    (True, True): (0.375, 0.875, 2.0),  # day,   < 30F
    (True, False): (0.5, 1.5, 3.0),  # day,   >= 30F
    (False, True): (0.75, 1.5, 3.0),  # night, < 30F
    (False, False): (1.0, 2.5, 4.0),  # night, >= 30F
}


def intensity_from_visibility(vis_mi, oat_f, daylight) -> int:
    if vis_mi is None or np.isnan(vis_mi):
        return LIGHT  # unknown visibility -> middle of -SN
    heavy, moderate, light = C.VIS_CUTS[(bool(daylight), oat_f < C.FREEZING_F)]
    if vis_mi <= heavy:
        return HEAVY
    if vis_mi <= moderate:
        return MODERATE
    if vis_mi <= light:
        return LIGHT
    return VERY_LIGHT


def classify_intensity(wx_flags: dict, vis_mi, oat_f, daylight) -> int:
    #Combined METAR + visibility scheme (FAA snowfall-intensity table).
    #Two sources:
      #1. METAR present weather decides WHETHER snow is falling.

      #2. The FAA visibility table decides HOW HARD it is falling.

      #3. Guard. FAA guidance notes the visibility table "may overestimate the
         #actual snowfall intensity" when snow is combined with an obscuration.
         #When one is reported alongside snow we cap the
         #value at what the METAR qualifier supports.
    if not wx_flags["snow_falling"]:
        return NONE
    level = intensity_from_visibility(vis_mi, oat_f, daylight)
    if wx_flags["obscured"]:
        level = min(level, wx_flags["qual_ceiling"])
    return max(level, VERY_LIGHT)  # snow is falling, so never NONE


# BUF's runways cross, so only one axis is active at a time
# Axis 05/23 runs 050-230; 14/32 runs 140-320.
# https://www.airnav.com/airport/KBUF
C.AXIS_05_23, C.AXIS_14_32 = 50.0, 140.0
C.CALM_KT = 3.0

def derive_runway_cfg(wind_dir, wind_kt) -> str:
    if pd.isna(wind_dir) or pd.isna(wind_kt) or wind_kt < C.CALM_KT:
        return C.DEFAULT_CFG  # calm -> the longer primary runway
    a = abs(np.cos(np.radians(wind_dir - C.AXIS_05_23)))
    b = abs(np.cos(np.radians(wind_dir - C.AXIS_14_32)))
    return C.RUNWAY_CFGS[0] if a >= b else C.RUNWAY_CFGS[1]

def circular_mean_deg(series: pd.Series) -> float:
    # Wind direction is circular: Average the unit vectors as per https://www.ndbc.noaa.gov/faq/wndav.shtml
    vals = series.dropna().to_numpy(dtype=float)
    if vals.size == 0:
        return np.nan
    rad = np.radians(vals)
    ang = np.degrees(np.arctan2(np.sin(rad).mean(), np.cos(rad).mean()))
    return float(round(ang, 6) % 360.0)

# Source: https://mesonet.agron.iastate.edu/request/coop/fe.phtml
def fetch_season(y1, m1, d1, y2, m2, d2, retries=C.IEM_RETRIES) -> pd.DataFrame:
    tag = f"{C.STATION}_{y1}{m1:02d}{d1:02d}_{y2}{m2:02d}{d2:02d}.csv"
    cached = C.IEM_RAW_CACHE / tag
    if cached.exists():
        print(f"  cache hit: {tag}")
        return pd.read_csv(cached, dtype={"wxcodes": "string"})

    url = (
        "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?"
        f"station={C.STATION}&data={C.IEM_FIELDS}&"
        f"year1={y1}&month1={m1}&day1={d1}&"
        f"year2={y2}&month2={m2}&day2={d2}&"
        f"tz={C.LOCAL_TZ}&format=onlycomma&missing=M&trace=T"
    )
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "DeiceBUF/1.0"})
            with urllib.request.urlopen(req, timeout=C.IEM_TIMEOUT_S) as resp:
                text = resp.read().decode("utf-8")
            break
        except (urllib.error.URLError, TimeoutError) as e:
            if attempt == retries:
                raise
            wait = 5 * attempt
            time.sleep(wait)

    lines = [ln for ln in text.splitlines() if not ln.startswith("#")]
    df = pd.read_csv(io.StringIO("\n".join(lines)), dtype={"wxcodes": "string"})
    C.IEM_RAW_CACHE.mkdir(exist_ok=True)
    df.to_csv(cached, index=False)
    print(f"  fetched {len(df):,} obs -> cached as {tag}")
    return df

def classify_observations(df_raw: pd.DataFrame) -> pd.DataFrame:
    # Per-observation classification, before any resampling.
    df = df_raw.copy()
    df["valid"] = pd.to_datetime(df["valid"])
    for col in ("tmpf", "vsby", "drct", "sknt"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["daylight"] = df["valid"].map(is_daylight)
    flags = df["wxcodes"].map(parse_wxcodes)
    df["snow_falling"] = [f["snow_falling"] for f in flags]
    df["off_table"] = [f["off_table"] for f in flags]

    # Temperature is only reported on full observations, not the 5-minute rows.
    # Carry it forward so every row can be classified.
    oat = df["tmpf"].ffill().bfill()

    df["intensity"] = [
        classify_intensity(f, v, t, d)
        for f, v, t, d in zip(flags, df["vsby"], oat, df["daylight"])
    ]
    return df

def to_hourly(df_obs: pd.DataFrame) -> pd.DataFrame:
    # Collapse observations to one row per hour for simplicity
    df = df_obs.copy()
    df["hour"] = df["valid"].dt.floor("h")

    g = df.groupby("hour")
    hourly = pd.DataFrame({
        "intensity": g["intensity"].agg(C.HOURLY_INTENSITY_AGG),
        "oat_f": g["tmpf"].mean(),
        "vis_mi": g["vsby"].min(),
        "wind_kt": g["sknt"].mean(),
        "off_table": g["off_table"].max(),
    })
    hourly["wind_dir"] = g["drct"].apply(circular_mean_deg)
    hourly = hourly.reset_index().dropna(subset=["oat_f"])

    hourly["cfg"] = [
        derive_runway_cfg(d, k) for d, k in zip(hourly["wind_dir"], hourly["wind_kt"])
    ]
    return hourly


def keep_snow_days(hourly: pd.DataFrame) -> pd.DataFrame:
    # Keep whole calendar days that saw active snow.
    hourly = hourly.copy()
    hourly["day"] = hourly["hour"].dt.date
    snowy = hourly.groupby("day")["intensity"].max() > NONE
    return hourly[hourly["day"].isin(snowy[snowy].index)].copy()

# Build table according to the schema
def build_weather_table(hourly: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame({
        "date": hourly["hour"],
        "minute": hourly["hour"].dt.hour * C.MINUTES_PER_HOUR + hourly["hour"].dt.minute,
        "intensity": hourly["intensity"].astype("int8"),
        "oat_f": hourly["oat_f"].round(1),
        "vis_mi": hourly["vis_mi"].round(2),
        "wind_dir": hourly["wind_dir"].round(1),
        "wind_kt": hourly["wind_kt"].round(1),
        "cfg": hourly["cfg"],
        "off_table": hourly["off_table"].astype("int8"), # New column to make decisions in the environment easier.
    })
    return out.sort_values("date").reset_index(drop=True)

# Hours belonging to an storm, +- the padding hours so we can get the NONE transitions.
def storm_window_mask(hourly: pd.DataFrame, pad=C.STORM_PAD_HOURS) -> pd.Series:
    snow = (hourly["intensity"] > NONE).to_numpy()
    mask = snow.copy()
    for k in range(1, pad + 1):
        mask |= np.roll(snow, k)
        mask |= np.roll(snow, -k)
    mask[:pad] = snow[:pad]
    mask[-pad:] = snow[-pad:]
    return pd.Series(mask, index=hourly.index)

# Fit WX[from][to] over consecutive hours inside storm windows.
# Ignore discontinuous periods (e.g. that are separated by more than 1 hour)
def fit_transition_matrix(hourly: pd.DataFrame) -> np.ndarray:
    df = hourly.sort_values("hour").reset_index(drop=True)
    in_storm = storm_window_mask(df).to_numpy()

    hours = df["hour"].to_numpy()
    inten = df["intensity"].to_numpy()

    counts = np.zeros((C.N_INTENSITY_STATES, C.N_INTENSITY_STATES))
    kept = skipped = 0
    for i in range(len(df) - 1):
        if not (in_storm[i] and in_storm[i + 1]):
            continue
        gap = (hours[i + 1] - hours[i]) / np.timedelta64(1, "h")
        if gap != 1.0:
            skipped += 1
            continue
        counts[inten[i], inten[i + 1]] += 1
        kept += 1

    rows = counts.sum(axis=1, keepdims=True)
    wx = np.divide(counts, rows, out=np.zeros_like(counts), where=rows != 0)
    for s in range(C.N_INTENSITY_STATES):
        if rows[s] == 0:
            wx[s, s] = 1.0
    return wx

def main():
    print("Fetching IEM ASOS observations for", C.STATION)
    raw = pd.concat([fetch_season(*s) for s in C.SEASONS], ignore_index=True)
    print(f"Total raw observations: {len(raw):,}\n")

    print("Classifying observations")
    obs = classify_observations(raw)
    print(f"Snow-bearing observations: {int(obs['snow_falling'].sum()):,}")
    print(f"Hours off the FAA snow table: {int(obs['off_table'].sum()):,}\n")

    print("Resampling to hourly and filtering to snow days")
    hourly = keep_snow_days(to_hourly(obs))
    print(f"Snow days: {hourly['day'].nunique()}   hours: {len(hourly):,}\n")

    table = build_weather_table(hourly)
    table.to_csv(C.WEATHER_TABLE_PATH, index=False)
    print(f"Wrote {C.WEATHER_TABLE_PATH.name}")

    print("\nFitting transition matrix")
    wx = fit_transition_matrix(hourly)
    pd.DataFrame(wx, index=C.INTENSITY_NAMES, columns=C.INTENSITY_NAMES).to_csv(C.TRANSITION_MATRIX_PATH)
    print(f"Wrote {C.TRANSITION_MATRIX_PATH.name}\n")
    print(pd.DataFrame(wx.round(4), index=C.INTENSITY_NAMES, columns=C.INTENSITY_NAMES).to_string())

if __name__ == "__main__":
    main()
