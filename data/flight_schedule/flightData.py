import sys
from pathlib import Path

import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, for constants.py
import constants as C

# All shared constants now live in /C.py.
# Load a combined CSV file of all flights into two parquet files: One just Buffalo, one containing all
def load_flight_data(filename, rename, buf_path=C.BUF_FLIGHTS_PATH,
                     all_path=C.ALL_FLIGHTS_PATH):
    df = pd.read_csv(filename, usecols=list(rename), dtype={"TAIL_NUM": str})
    df = df.rename(columns=rename)

    # Get rid of the 12AM time attached to all FlightDate values for some reason
    raw = df["FlightDate"]
    parsed = pd.to_datetime(df["FlightDate"], format="%m/%d/%Y %I:%M:%S %p") # Try and parse as two date formats just in case, might catch some NaN's
    if parsed.isna().any():
        gap = parsed.isna()
        parsed[gap] = pd.to_datetime(raw[gap], format="%m/%d/%Y", errors="coerce")
    df["FlightDate"] = parsed.dt.normalize()

    df.to_parquet(all_path)
    df_buff = df[df["Origin"] == C.ORIGIN_CODE]
    df_buff.to_parquet(buf_path) # Just BUF
    return df, df_buff

# Converts string of BTS integer clock to integer minutes since midnight
# E.g. 17:50 (5:50pm) --> 1070
def hhmm_to_minutes(str_time):
    t = pd.to_numeric(str_time, errors="coerce") # Replace invalid with NaN
    t = t.where(t != C.BTS_MIDNIGHT, 0) # bts writes 12 AM as 2400 instead of 0; 0 is midnight
    t = (t // 100) * C.MINUTES_PER_HOUR + (t % 100)  # hour times 60 minutes per hour plus remainder minutes
    return t

# Converts minutes since midnight to absolute minutes since 01/01/2023 for date-independent times where needed like for gate assignment
def to_abs_minutes(dates, minutes):
    return (dates - C.EPOCH).dt.days * C.MINUTES_PER_DAY + minutes # 1440 minutes in a day

# Derive the has_downline field based on all-US flight data
def downline_lookup(all_flights_dataframe):
    df = all_flights_dataframe[["Tail_Number", "FlightDate", "CRSDepTime"]].copy() # Isolate only relevant fields
    df["dep_min"] = hhmm_to_minutes(df["CRSDepTime"]) # convert scheduled departure time to mintues since midnight
    df = df.dropna(subset=["Tail_Number", "dep_min"]) # remove any invalid entries
    return df.groupby(["Tail_Number", "FlightDate"])["dep_min"].max() # get the last flight a given plane has to take on a day

def assign_has_downline(buf_flights, lookup_dataframe):
    key = pd.MultiIndex.from_arrays([buf_flights["tail"], buf_flights["date"]]) # a buffalo departing flight for a specific plane on a specific day
    last = lookup_dataframe.reindex(key).to_numpy() # the last flight a given plane has to take on a day
    out = buf_flights["sched_dep_local"].to_numpy() < last # assume already converted time
    return np.nan_to_num(out, nan=0).astype("int8") # mark any invalids as not having a downline to be safe

# Guesstimate the size of the plane based on the documented assumptions
# Operating != marketing -> regional feed -> regional jet
def assign_size(carrier_mkt, carrier_op):
    return np.where(carrier_mkt != carrier_op, C.SIZE_REGIONAL, C.SIZE_NARROWBODY)

# Assign the gate based on the documented round-robin and overflow rules
# For any given day, takes the lowest-numbered free gate in the flight's carrier-owned range
# Falls back to common use gates for overflow, unreserved carriers
# Assume a gate is held from sched_dep - C.GATE_HOLD_BEFORE to sched_dep - C.GATE_HOLD_AFTER
# Returns a series of INTERNAL gate indices (e.g. the zero indexed ones skipping gate 13 and 17 which DNE
def assign_gates(df, carrier_gates, common_use, gate_index):
    out = pd.Series(index=df.index, dtype="object") # Returns a series (array) of objects
    free_at = {} # what time is a given gate free at
    NEVER_USED = -10 ** 9 # a small number no valid time should ever be less than

    for idx, row in df.sort_values("abs_min").iterrows(): # Sort by abs_min so cross-day gate reservations are respected
        start = row["abs_min"] - C.GATE_HOLD_BEFORE # When the plane starts occupying its gate
        end = row["abs_min"] + C.GATE_HOLD_AFTER # When the plane leaves it gate free to another plane

        # carrier's own gates first, then NFTA common-use
        candidates = carrier_gates.get(row["carrier_mkt"], []) + common_use

        chosen = None
        for g in candidates:
            if free_at.get(g, NEVER_USED) <= start:
                chosen = g
                break
        if chosen is None:
            # fully saturated: take whichever frees soonest
            chosen = min(candidates, key=lambda g: free_at.get(g, NEVER_USED))

        free_at[chosen] = end
        out[idx] = chosen

    return out.map(gate_index).astype("int16") # map to internal gate indices

# Build the flights table from the raw BUF departure data from BTS
def build_flights_table(buf, all_flights, carrier_gates, common_use, gate_index):
    out = pd.DataFrame(index=buf.index)

    out["date"] = buf["FlightDate"] # flight date already cleaned on load
    out["sched_dep_local"] = hhmm_to_minutes(buf["CRSDepTime"]) # convert to minutes since midnight
    out["carrier_mkt"] = buf["Marketing_Airline_Network"]
    out["carrier_op"] = buf["Operating_Airline"]
    out["tail"] = buf["Tail_Number"]
    out["dep_delay_irl"] = pd.to_numeric(buf["DepDelay"], errors="coerce") # float string to a number, NaN if conversion is impossible
    out["was_cancelled_irl"] = (
        pd.to_numeric(buf["Cancelled"], errors="coerce").fillna(0).astype("int8") # assume not cancelled if no data is present
    )

    # a flight with no scheduled departure time is unusable
    out = out.dropna(subset=["sched_dep_local"])
    out["sched_dep_local"] = out["sched_dep_local"].astype("int32") # already converted to minutes since midnight above
    out["ready_at_local"] = out["sched_dep_local"] - C.BOARDING_TIME# guesstime base ready_at time as 15 minutes before scheduled departure

    # Absolute timeline in minutes since the 01/01/2023 epoch for date independent computations like gate assignment
    out["abs_min"] = to_abs_minutes(out["date"], out["sched_dep_local"]) # scheduled time in abs minutes

    # ready_at_local goes negative for departures before 00:15
    # ready_abs is the one episode generation should use; keep the local column for display only.
    out["ready_abs"] = out["abs_min"] - C.BOARDING_TIME

    out["size"] = assign_size(out["carrier_mkt"], out["carrier_op"]).astype("int8")
    out["has_downline"] = assign_has_downline(out, downline_lookup(all_flights))
    out["gate"] = assign_gates(out, carrier_gates, common_use, gate_index)

    out = out.sort_values("abs_min").reset_index(drop=True) # don't need the old indices post-drops anymore
    out.insert(0, "fl_uid", np.arange(len(out), dtype="int32"))
    return out

# Estimate runway separation requirements from actual data
# mode gap between consecutive wheels-off times in minutes (BUF only has one active runway)
# use mode rather than mean bc periods without a lot of flights can drag it upward
# Caveat: Arrials which share the runway are omitted, so this will run larger than actual. Estimate by dividing at 2 if number produced is unreasonable
def measure_runway_sep(buf, max_gap=C.RUNWAY_GAP_MAX_MIN):
    df = buf.dropna(subset=["WheelsOff"]).copy() # Can't use flights without WheelsOff times
    df["wo_min"] = hhmm_to_minutes(df["WheelsOff"]) # Convert to min-since-midnight
    df = df.dropna(subset=["wo_min"])

    wo_abs = to_abs_minutes(df["FlightDate"], df["wo_min"]) # convert to absolute time

    d = np.diff(np.sort(wo_abs.to_numpy())) # compute the differences between takeoff
    gaps = d[(d > 0) & (d <= max_gap)].astype(int) # don't let the gap be more than 30 minutes bc that's likely a slow period or not accounting for incoming flights
    return int(np.bincount(gaps).argmax()), gaps # take the mode

# ===== Weather Dependent =====

# Load the hourly weather trace.
def load_weather_table(path=C.WEATHER_TABLE_PATH):
    wx = pd.read_csv(path, parse_dates=["date"])
    wx["day"] = wx["date"].dt.date
    wx["hour"] = wx["date"].dt.hour
    return wx

# Attach weather data to the buf flight schedule
# Return a combined dataframe for querying/calculations
def attach_weather(buf, weather):
    # "Temporary" fields not from load marked with _
    df = buf.copy()
    df["_dep_min"] = hhmm_to_minutes(df["DepTime"])  # Actual gate-out, minutes since midnight
    df = df.dropna(subset=["_dep_min"]) # Remove invalid entries
    df["_day"] = df["FlightDate"].dt.date
    df["_hour"] = (df["_dep_min"] // C.MINUTES_PER_HOUR).astype(int)
    wx = weather[["day", "hour", "intensity", "cfg", "oat_f"]]
    return df.merge(wx, left_on=["_day", "_hour"], right_on=["day", "hour"], how="inner")

# Estimate a baseline for how long each carrier takes to taxi their planes (IRL carrier gates are clustered, so they have similar distances to the runway)
# Take a low percentile (default 20) because the real data includes queueing delays in its values which we want to simulate seperatley as it is dependent on the crew agent's choices
# Use only clear days to minimize the impact of weather
def taxi_floor_by_carrier(buf_wx, pct=C.TAXI_FLOOR_PCT, clear_only=C.TAXI_CLEAR_ONLY):
    df = buf_wx.dropna(subset=["TaxiOut"]) # can't use no-taxiout entries
    if clear_only:
        df = df[df["intensity"] == C.INTENSITY_NONE]
    return df.groupby(["cfg", "Marketing_Airline_Network"])["TaxiOut"].quantile(pct / 100)

# Estimate a floor for taxi-by-gate based on the airline's real taxi times.
# Carrier's gates cluster in physical space, so their taxi-out distributions are a usable proxy for time by terminal region
# NFTA gates get overall median
# FINDING: The config dimension turns out to be nearly flat
# at BUF. Measured on our data the spread ACROSS CARRIERS within one config is ~4 min
# but the spread ACROSS CONFIGS within one carrier is <= 1 min,
# Kept because it costs nothing and the data was already gathered.
def build_taxi_by_gate(buf_wx, carrier_gates, gate_index, common_use,
                       pct=C.TAXI_FLOOR_PCT, clear_only=C.TAXI_CLEAR_ONLY):
    floors = taxi_floor_by_carrier(buf_wx, pct, clear_only)
    table = {}

    for cfg in floors.index.get_level_values("cfg").unique():
        per_carrier = floors.xs(cfg, level="cfg")
        default = float(per_carrier.median())  # use median as default
        cfg_table = {}

        for g in common_use:
            if g in gate_index:  # use internal indices
                cfg_table[gate_index[g]] = default  # assign median default

        for carrier, gates in carrier_gates.items():
            val = float(per_carrier.get(carrier, default))
            for g in gates:
                if g in gate_index:
                    cfg_table[
                        gate_index[g]] = val  # Assign the floor value for the carrier to the taxi time for its gates
        table[cfg] = cfg_table
    return table

# Days where so much was cancelled that the airport was effectively closed.
# These are not de-icing coordination problems; HOT in these conditions is less than even taxi-time!
def closure_days(flights_table, max_rate=C.MAX_CANCEL_RATE):
    by_day = flights_table.groupby(flights_table["date"].dt.date)["was_cancelled_irl"]
    rate = by_day.sum() / by_day.size()
    return set(rate[rate > max_rate].index)


# Enumerate every usable 6-hour episode window and record what reset() needs to build it.
#
# Filtering at WINDOW level, not day level, is the point of this function.
# NOTE on train/eval splits: windows overlap by default (stride 1h), so two windows from the
# same day share hours and flights. Split by SEASON or by DAY, never randomly across windows,
# or the eval set leaks into training.
def build_episode_index(flights, weather, episode_hours=C.EPISODE_HOURS,
                        stride=C.WINDOW_STRIDE_HOURS, verbose=True):
    # Exclude days we can consider the airport to be effectively closed
    excluded = closure_days(flights)
    wx = weather[~weather["day"].isin(excluded)]

    rows = []
    rejected = {"jobs": 0, "snow": 0, "heavy": 0, "gaps" : 0}

    for day, wx_day in wx.groupby("day"):
        wx_day = wx_day.sort_values("hour")
        if len(wx_day) < episode_hours: # Less hours than the episode length, don't worry about this day
            continue

        fl_day = flights[flights["date"].dt.date == day]
        if fl_day.empty: # No flights that day
            continue

        inten = wx_day["intensity"].to_numpy()
        cfgs = wx_day["cfg"].to_numpy()
        hours = wx_day["hour"].to_numpy()

        for i in range(0, len(wx_day) - episode_hours + 1, stride):
            win_i = inten[i:i + episode_hours]  # Window calculation
            start_min = int(hours[i]) * C.MINUTES_PER_HOUR
            end_min = start_min + episode_hours * C.MINUTES_PER_HOUR

            # Jobs are flights whose scheduled departure falls inside the window
            n_jobs = int(((fl_day["sched_dep_local"] >= start_min) &
                          (fl_day["sched_dep_local"] < end_min)).sum())

            snow_hrs = int((win_i > C.INTENSITY_NONE).sum()) # NONE is 0
            heavy_hrs = int((win_i == C.INTENSITY_HEAVY).sum())

            win_h = hours[i:i + episode_hours]
            if int(win_h[-1]) - int(win_h[0]) != episode_hours - 1:
                rejected["gaps"] += 1
                continue

            if not (C.N_JOBS_MIN <= n_jobs <= C.N_JOBS_MAX):
                rejected["jobs"] += 1
                continue
            if snow_hrs < C.SNOW_HOURS_REQUIRED:
                rejected["snow"] += 1
                continue
            if heavy_hrs > C.MAX_HEAVY_HOURS:
                rejected["heavy"] += 1
                continue

            # One runway config for the whole episode: take the modal hour.
            win_cfg = pd.Series(cfgs[i:i + episode_hours]).mode().iat[0]

            rows.append({
                "date": pd.Timestamp(day),
                "start_min": start_min,
                "end_min": end_min,
                "n_flights": n_jobs,
                "snow_hrs": snow_hrs,
                "heavy_hrs": heavy_hrs,
                "max_intensity": int(win_i.max()),
                "cfg": win_cfg,
                "season": _season_of(day),
            })

    idx = pd.DataFrame(rows).sort_values(["date", "start_min"]).reset_index(drop=True)
    if not idx.empty:
        idx.insert(0, "episode_id", np.arange(len(idx), dtype="int32"))

    if verbose:
        print(f"  closure days excluded : {len(excluded)}  {sorted(excluded)}")
        print(f"  windows rejected      : {rejected}")
        print(f"  episodes kept         : {len(idx)} across "
              f"{idx['date'].nunique() if not idx.empty else 0} days")
    return idx


# Which winter a date belongs to, for holding one season out of training
def _season_of(day):
    return day.year if day.month >= C.SEASON_SPLIT_MONTH else day.year - 1

def compute_summary_statistics(flight_table_file, buf_file, weather=None):
    print("===== Summary Statistics =====")
    df = pd.read_parquet(flight_table_file)
    buf_df = pd.read_parquet(buf_file)

    print("Total Flights: ", len(df))
    # Compute total count of flights at each gate to assure a reasonable distribution
    print("Flights assigned to each gate (internal index)")
    print(df["gate"].value_counts().to_string())
    print()

    # Sizes
    print("Plane body size distribution: ")
    regional = (df["size"] == C.SIZE_REGIONAL).sum()
    narrow_body = (df["size"] == C.SIZE_NARROWBODY).sum()
    print(f"Regional: {regional}, Narrowbody : {narrow_body}")
    print()

    # Has Downline
    print(f"Number of flights with down-lines: {(df["has_downline"] == 1).sum()}")
    print()

    # Print Estimated Runway Separation
    print(f"Estimated Runway Separation: {measure_runway_sep(buf_df)}")
    print()

    if weather is None:
        print("No weather table -- skipping taxi-by-gate and episode index")
        return

    # Print Estimated taxi-by-gate, now split by runway config and clear hours only
    buf_wx = attach_weather(buf_df, weather)
    print(f"BUF departures matched to a weather hour: {len(buf_wx)} of {len(buf_df)}")
    print()

    print("Taxi floor by config and carrier (20th pct, clear hours):")
    print(taxi_floor_by_carrier(buf_wx).round(1).to_string())
    print()

    taxi_by_gate = build_taxi_by_gate(buf_wx, C.CARRIER_GATES, C.GATE_INDEX, C.COMMON_USE)
    print("Estimated base taxi time by gate, per config: ")
    print(taxi_by_gate)
    print()

    # Episode index
    print("Episode index:")
    idx = build_episode_index(df, weather)
    if not idx.empty:
        print()
        print("Episodes per season:")
        print(idx.groupby("season").size().to_string())
        print()
        print("Snow hours per episode:")
        print(idx["snow_hrs"].value_counts().sort_index().to_string())
    return idx

if __name__ == "__main__":
    # Load the BUF flights into parquet files (big data format)
    df_all_flights, df_buff = load_flight_data(filename=C.ALL_FLIGHTS_CSV, rename=C.RENAME)

    # Build the prelimiary flights table
    flights_table = build_flights_table(df_buff, df_all_flights, C.CARRIER_GATES, C.COMMON_USE, C.GATE_INDEX)
    flights_table.to_parquet(C.FLIGHT_TABLE)

    # Calculate runway sep
    runway_sep = measure_runway_sep(df_buff)
    print(runway_sep)

    # Weather trace from data_generator.py -- needed for taxi config split and episodes
    weather = load_weather_table()

    idx = compute_summary_statistics(C.FLIGHT_TABLE, C.BUF_FLIGHTS, weather)
    if idx is not None and not idx.empty:
        idx[idx.max_intensity >= 3].groupby("season").size()
        idx.to_parquet(C.EPISODE_INDEX)
        print(f"\nWrote {C.EPISODE_INDEX} ({len(idx)} episodes)")