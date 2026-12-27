from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
FLIGHT_DIR = ROOT / "data" / "flight_schedule"
WEATHER_DIR = ROOT / "data" / "weather_data"
HOT_DIR = ROOT / "data" / "hot_table"
TRAVEL_DIR = ROOT / "data" / "travel_time"
RESULTS_DIR = ROOT / "results"

# File names, kept separate so they can be referenced without the full path
ALL_FLIGHTS = "all_flights.parquet"
ALL_FLIGHTS_CSV = "all_flights.csv"
BUF_FLIGHTS = "buf_flights.parquet"
FLIGHT_TABLE = "flights_table.parquet"
EPISODE_INDEX = "episode_index.parquet"
HOT_TABLE = "hot_table.csv"
GATE_DISTANCE_TABLE = "gate_distance.csv"
WEATHER_TABLE = "weather_table_2023_2026_snow_days.csv"
TRANSITION_MATRIX_TABLE = "wx_transition_matrix.csv"
TRAIN_RESULTS = "train.csv"
EVAL_RESULTS = "eval.csv"
SWEEP_RESULTS = "sweep.csv"      # Pad-timing sensitivity sweep (experiments/pad_sweep.py)

# Full paths
ALL_FLIGHTS_CSV_PATH = FLIGHT_DIR / ALL_FLIGHTS_CSV
ALL_FLIGHTS_PATH = FLIGHT_DIR / ALL_FLIGHTS
BUF_FLIGHTS_PATH = FLIGHT_DIR / BUF_FLIGHTS
FLIGHT_TABLE_PATH = FLIGHT_DIR / FLIGHT_TABLE
EPISODE_INDEX_PATH = FLIGHT_DIR / EPISODE_INDEX
WEATHER_TABLE_PATH = WEATHER_DIR / WEATHER_TABLE
TRANSITION_MATRIX_PATH = WEATHER_DIR / TRANSITION_MATRIX_TABLE
HOT_TABLE_PATH = HOT_DIR / HOT_TABLE
GATE_DISTANCE_PATH = TRAVEL_DIR / GATE_DISTANCE_TABLE
IEM_RAW_CACHE = WEATHER_DIR / "_iem_raw_cache"
TRAIN_RESULTS_PATH = RESULTS_DIR / TRAIN_RESULTS
EVAL_RESULTS_PATH = RESULTS_DIR / EVAL_RESULTS
SWEEP_RESULTS_PATH = RESULTS_DIR / SWEEP_RESULTS

# Time
TICK_MINUTES = 1
MINUTES_PER_HOUR = 60
MINUTES_PER_DAY = 1440
HORIZON = 360

# DRAIN: ticks at the END of the horizon in which NO NEW FLIGHT is admitted.
# The episode still runs the full HORIZON; the last DRAIN ticks exist so the
# aircraft already on the ramp can finish. Without it the metric is dominated by the clock.
DRAIN = 60

# Absolute-minute timeline anchor.
EPOCH = pd.Timestamp("2023-01-01")


# Gates
GATE_LABELS = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "10",
               "11", "12", "14", "15", "16", "18", "19", "20",
               "21", "22", "23", "24", "25", "26"]

GATE_INDEX = {g: i for i, g in enumerate(GATE_LABELS)}
N_GATES = len(GATE_LABELS)

# Gates leased to each carrier.
# Source: https://www.buffaloairport.com/traveler-info/in-the-terminal/airport-maps
CARRIER_GATES = {
    "AA": ["4", "5", "6"],
    "B6": ["7", "8"],
    "UA": ["10", "12", "14"],
    "WN": ["15", "16", "18"],
    "DL": ["20", "22", "23", "25"],
    "F9": ["3"],
}

# NFTA-owned gates, used for overflow and for carriers with no lease
COMMON_USE = ["1", "2", "9", "11", "19", "21", "24", "26"]

# IATA codes: https://www.iata.org/en/publications/directories/code-search/
CODE_TO_CARRIER = {
    "AA": "American Airlines",
    "B6": "jetBlue Airways",
    "UA": "United Airlines",
    "WN": "Southwest Airlines",
    "DL": "Delta Airlines",
    "F9": "Frontier Airlines",
}

DEPOT_GATE_LABEL = "12"                # mid-terminal, so refilling is not free from one end
DEPOT_GATE = GATE_INDEX[DEPOT_GATE_LABEL]


N_CREWS = 2

TANK_I_MAX = 1800.0                    # gallons of Type I at a full refill -- trucks usually carry 1500-2500 gallons of fluid total, assume BUF is on the
                                       #                                       smaller side; 4x amount used for narrowbody class plane
TANK_IV_MAX = 180.0                    # gallons of Type IV at a full refill
REFILL_TIME = 8                        # ticks to fill both tanks at the depot

# Spray time (ticks) and volume (gallons) by size class. Magnitudes are
# plausible rather than measured -- tune once the environment runs.
SPRAY_I = {0: 6, 1: 20}                 # [!] Tune
SPRAY_IV = {0: 6, 1: 15}                # [!] additional ticks for the overspray
GAL_I = {0: 225, 1: 450}               # [!] # https://teterborousersgroup.org/wp-content/uploads/2018/01/2018QuizPwrPt..pdf
                                             # Around 150-300 gallons needed for regional class
                                             # Around 400-500 for a 737 as per https://simpleflying.com/how-much-cost-airline-de-ice-boeing-777/
GAL_IV = {0: 30, 1: 60}                # [!] # A narrowbody would require around 60 additional gallons of Type IV; a smaller jet 20-50
                                             # https://talesfromtheterminal.com/2018/02/16/airline-fees-that-they-have-to-pay/
                                             # https://nbaa.org/aircraft-operations/safety/in-flight-safety/aircraft-icing/deicing-dollars-and-sense/

P_BREAKDOWN = 0.0008                   # per crew per tick
OOS_DURATION = (20, 60)                # ticks, uniform

# Physically plausible outside air temperatures at BUF. Used only to sanity
# check a weather trace, not to clip real data.
OAT_MIN_F, OAT_MAX_F = -40.0, 100.0


# Runways
# BUF's runways cross, so only one axis is active at a time.
RUNWAY_CFGS = ["05/23", "14/32"]
AXIS_05_23 = 50.0                      # runway heading, degrees
AXIS_14_32 = 140.0
CALM_KT = 3.0                          # below this, wind does not pick the runway
DEFAULT_CFG = "05/23"                  # the longer primary, used when calm

RUNWAY_SEP = 2                         # ticks between consecutive departures
RUNWAY_GAP_MAX_MIN = 30                # ignore wheels-off gaps longer than this when measuring


# Flight Data
# Source: BTS Marketing Carrier On-Time Performance
# https://www.transtats.bts.gov/Fields.asp?gnoyr_VQ=FGK
# Nov-March 2023-24, 2024-25, 2025-26 (post-COVID, to reduce distortion)

ORIGIN_CODE = "BUF"
BTS_MIDNIGHT = 2400                    # BTS writes midnight as 2400 rather than 0

# BTS column names -> the names we use
RENAME = {
    "FL_DATE":            "FlightDate",
    "ORIGIN":             "Origin",
    "MKT_UNIQUE_CARRIER": "Marketing_Airline_Network",
    "OP_UNIQUE_CARRIER":  "Operating_Airline",
    "TAIL_NUM":           "Tail_Number",
    "OP_CARRIER_FL_NUM":  "Flight_Number_Operating_Airline",
    "CRS_DEP_TIME":       "CRSDepTime",
    "DEP_TIME":           "DepTime",
    "DEP_DELAY":          "DepDelay",
    "TAXI_OUT":           "TaxiOut",
    "WHEELS_OFF":         "WheelsOff",
    "WEATHER_DELAY":      "WeatherDelay",
    "CANCELLED":          "Cancelled",
    "DISTANCE":           "Distance",
}

FLIGHTS_TABLE_COLUMNS = [
    "fl_uid",            # Internal unique flight id (int)
    "date",              # Flight date, datetime64
    "sched_dep_local",   # Scheduled departure, minutes since midnight
    "abs_min",           # Scheduled departure, minutes since EPOCH (date-independent)
    "ready_at_local",    # ESTIMATE: sched_dep_local - BOARDING_TIME
    "ready_abs",         # abs_min - BOARDING_TIME; use this, not ready_at_local
    "carrier_mkt",       # Carrier on the ticket, two-letter code
    "carrier_op",        # Carrier actually operating, two-letter code
    "tail",              # Tail number (airframe id)
    "size",              # ESTIMATE: see SIZE_* below
    "gate",              # ESTIMATE: internal gate index, see assign_gates
    "has_downline",      # Airframe has a later flight the same day. 0/1
    "dep_delay_irl",     # Actual delay in minutes
    "was_cancelled_irl", # Cancelled in reality. 0/1
]

# Plane size class. ESTIMATE: operating != marketing implies regional feed,
# since mainline carriers generally operate their own narrowbodies.
SIZE_REGIONAL = 0
SIZE_NARROWBODY = 1

BOARDING_TIME = 15                     # minutes before sched_dep that boarding completes
GATE_HOLD_BEFORE = 45                  # minutes before sched_dep the gate is occupied
GATE_HOLD_AFTER = 10                   # minutes after sched_dep the gate frees


# Intensity
INTENSITY_NONE = 0
INTENSITY_VERY_LIGHT = 1
INTENSITY_LIGHT = 2
INTENSITY_MODERATE = 3
INTENSITY_HEAVY = 4                    # no fluid regime is legal in heavy snow

N_INTENSITY_STATES = 5
INTENSITY_NAMES = ["NONE", "VERY_LIGHT", "LIGHT", "MODERATE", "HEAVY"]


# Weather
# Iowa Environmental Mesonet ASOS archive
# https://mesonet.agron.iastate.edu/request/download.phtml
STATION = "BUF"
# KBUF weather station: https://www.weather.gov/wrh/timeseries?site=kbuf
LAT, LON = 42.9400, -78.7360           # degrees north / east (west is negative)
LOCAL_TZ = "America/New_York"
IEM_FIELDS = "tmpf,vsby,wxcodes,p01i,drct,sknt"
IEM_TIMEOUT_S = 180
IEM_RETRIES = 3

SEASONS = [                            # Nov 1 -> Apr 1
    (2023, 11, 1, 2024, 4, 1),
    (2024, 11, 1, 2025, 4, 1),
    (2025, 11, 1, 2026, 4, 1),
]

TRAINING_SEASONS = (2023, 2024)
EVAL_SEASON = (2025,)

# Hourly intensity is the MAX over the hour's observations, not the mean: a
# five-minute burst fails fluid for that whole hour's aircraft. Visibility is
# aggregated with MIN so the two agree by construction.
HOURLY_INTENSITY_AGG = "max"

# Hours either side of a contiguous snow run that still count as storm, so
# onset and cessation appear in the fitted transition matrix.
STORM_PAD_HOURS = 2

# FAA Classification
FREEZING_F = 30                        # -1 C, the FAA table's temperature split

# Mid-month civil twilight at KBUF in LOCAL CLOCK TIME, hours since midnight.
# Civil twilight rather than sunrise/sunset because the FAA day/night split
# tracks usable daylight. https://www.weather.gov/fsd/twilight
CIVIL_TWILIGHT = {
    11: (6.7, 17.5),
    12: (7.1, 17.2),
    1:  (7.2, 17.6),
    2:  (6.8, 18.2),
    3:  (6.7, 19.5),
}
FALLBACK_TWILIGHT = (7.0, 18.0)        # outside Nov-Mar

# "Snowfall Intensities as a Function of Prevailing Visibility", FAA Holdover
# Time Guidelines. Statute miles; a reading at or below a cut takes that level.
#   (is_daylight, is_cold) -> (heavy_max, moderate_max, light_max)
VIS_CUTS = {
    (True,  True):  (0.375, 0.875, 2.0),   # day,   < -1 C
    (True,  False): (0.5,   1.5,   3.0),   # day,   >= -1 C
    (False, True):  (0.75,  1.5,   3.0),   # night, < -1 C
    (False, False): (1.0,   2.5,   4.0),   # night, >= -1 C
}

# METAR present-weather groups
SNOW_PREC = {"SN", "SG"}               # snow, snow grains
LIQUID_PREC = {"RA", "DZ"}             # makes it a mix, not pure snow
OTHER_FROZEN = {"PL", "IC", "GR", "GS"}
NOT_FALLING = {"BL", "DR"}             # blowing / drifting; already on the ground

# ASOS reports only three intensity levels, so "-SN" spans VERY_LIGHT and LIGHT.
QUALIFIER_CEILING = {
    "-": INTENSITY_LIGHT,
    "":  INTENSITY_MODERATE,
    "+": INTENSITY_HEAVY,
}


# HOT

REGIME_TYPE_I = 0                      # Type I only
REGIME_TYPE_I_IV = 1                   # Type I, then a Type IV overspray

# Type IV does not work below its lowest operational use temperature
TYPE_IV_LOUT_F = -13

# Crew Travel
TRUCK_SPEED_MPH = 5
OVERHEAD_MOVE_MIN = 5                  # fixed cost of starting and stopping a move
FT_PER_MIN_PER_MPH = 88                # 1 mph = 88 ft/min


# Taxi Calibration
# TaxiOut is gate-out to wheels-off, so it already contains the queue wait.
# A low percentile strips that out and leaves the physical taxi floor.

TAXI_FLOOR_PCT = 20
TAXI_CLEAR_ONLY = True                 # calibrate on clear hours; snow hours include de-icing


# Episode Generation
EPISODE_HOURS = HORIZON // MINUTES_PER_HOUR
WINDOW_STRIDE_HOURS = 1                # how far to slide when enumerating candidates

N_JOBS_MIN = 15
N_JOBS_MAX = 25

SNOW_HOURS_REQUIRED = 3                # below this the window teaches nothing
MAX_HEAVY_HOURS = 3                    # above this nothing is legal, so it also teaches nothing

# Above this fraction of cancellations the airport was effectively shut, not
# busy.
MAX_CANCEL_RATE = 0.60

SEASON_SPLIT_MONTH = 7                 # a winter is labelled by the year it starts in

# OBSERVATIONS
OBS_SLOTS = 5                  # Job slots in each agent's observation (e.g. keep observations a constant size
                               # No matter how many jobs there really are.
CREW_SLOT_FEATURES = 4         # slack, travel, size, is_real
RAMP_SLOT_FEATURES = 5         # hot_rem, time_to_wo, margin, has_downline, is_real

OBS_CREW_LEN = 6 + (N_INTENSITY_STATES + 2) + OBS_SLOTS * CREW_SLOT_FEATURES + 2
OBS_RAMP_LEN = OBS_SLOTS * RAMP_SLOT_FEATURES + N_INTENSITY_STATES + 5

# Extra features the centralized critic sees
# t/horizon, one count per job status (11), runway closed, pad mode.
OBS_GLOBAL_LEN = 1 + 11 + 2

# Slack (sched_dep - t) is ONE-SIDED. Slack can never exceed +BOARDING_TIME
# for any aircraft a crew can see.
# This maps [-SLACK_LATE_SCALE, +BOARDING_TIME] onto the full range instead.
SLACK_LATE_SCALE = HORIZON // 2

# Holdover is a BUDGET OF PROTECTION.
# An aircraft sprayed under conditions worth H_spray minutes of holdover burns
# that budget at a rate set by the conditions it is ACTUALLY sitting in.
# burn per tick = HOT(conditions at spray) / HOT(conditions now)
# Unchanged weather --> 1.0 per tick.
# HOT_BURN_MAX caps the rate where the FAA tables give no holdover at all.
HOT_BURN_MAX = 10.0

HOT_SCALE = 135                # ticks; the largest hot_high in hot_table.csv.
TAXI_FLOOR_DEFAULT = 11        # ticks; median of the per-carrier p20 TaxiOut
                               # floors in the BTS data. Used only until reset()
                               # attaches a real per-gate table to the state

# Weather impact on runway
# Minutes between consecutive departures, by snowfall intensity.
RUNWAY_SEP_BY_INTENSITY = {                # [!] ASSUMPTION, not measured
    INTENSITY_NONE:       RUNWAY_SEP,      # 2, the value fitted from BTS
    INTENSITY_VERY_LIGHT: RUNWAY_SEP,
    INTENSITY_LIGHT:      3,
    INTENSITY_MODERATE:   4,
    INTENSITY_HEAVY:      6,
}

# Runway closures for snow removal.
SNOW_ACCUM_PER_TICK = {                    # [!] ASSUMPTION, arbitrary units
    INTENSITY_NONE:       0.0,
    INTENSITY_VERY_LIGHT: 0.3,
    INTENSITY_LIGHT:      0.6,
    INTENSITY_MODERATE:   1.0,
    INTENSITY_HEAVY:      2.0,
}
PLOW_TRIGGER = 60.0                        # [!] accumulation that forces a plow
CLOSURE_DURATION = 15                      # [!] ticks the runway stays shut

# Pad Mode Constants
PAD_TO_RUNWAY = 4 # Taxi-times from gates spread about 8/12 minutes. Assume a deicing pad would theoretically go near the runway
                  # Like in-between the legs of 5 and 14.
PAD_DETOUR = 2    # Extra taxi for entering/leaving a bay.
PAD_SETUP = 2	  # Crew positioning at a bay (replaces gate-to-gate travel)


# AGENT NAMES
RAMP = "ramp"
CREW_PREFIX = "crew_"

# ACTION NAMES
# Most actions are an index into the queue (release job i) or job list (serve job i with regime j)
NOOP_ACTION = 0
CREW_REFILL_ACTION = 1
RAMP_ACTIONS = ["NOOP_ACTION", "RELEASE_SLOT_0_ACTION", "RELEASE_SLOT_1_ACTION", "RELEASE_SLOT_2_ACTION", "RELEASE_SLOT_3_ACTION", "RELEASE_SLOT_4_ACTION"]
CREW_ACTIONS_FULL = ["NOOP_ACTION", "CREW_REFILL_ACTION", "SERVE_JOB_0_I_ACTION", "SERVE_JOB_0_IV_ACTION", "SERVE_JOB_1_I_ACTION", "SERVE_JOB_1_IV_ACTION",
                "SERVE_JOB_2_I_ACTION", "SERVE_JOB_2_IV_ACTION", "SERVE_JOB_3_I_ACTION", "SERVE_JOB_3_IV_ACTION", "SERVE_JOB_4_I_ACTION", "SERVE_JOB_4_IV_ACTION"]
CREW_ACTIONS_NO_iv = ["NOOP_ACTION", "CREW_REFILL_ACTION", "SERVE_JOB_0_I_ACTION", "SERVE_JOB_1_I_ACTION",
                "SERVE_JOB_2_I_ACTION", "SERVE_JOB_3_I_ACTION", "SERVE_JOB_4_I_ACTION"]