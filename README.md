# DeiceBUF

**Multi-agent reinforcement learning for winter aircraft deicing at Buffalo-Niagara International Airport (BUF): Should crews keep deicing at the gates, or move to a central pad?**

DeiceBUF is a multi-agent environment ([PettingZoo](https://pettingzoo.farama.org) `ParallelEnv`) built from real BUF flight schedules, weather observations and FAA holdover-time tables. It runs the same storms under two airport layouts and compares heuristic rule-based dispatch against deicing crews trained with MAPPO, implemented from scratch in PyTorch.

![Replay of one storm: MAPPO crews at the gates (left) vs FCFS crews at a central pad (right)](assets/demo.gif)

*One storm from the 2025–26 evaluation winter, same flights on both sides, played at 2× speed. Left: crews trained with MAPPO, deicing at the gates. Right: first-come-first-served crews at a central pad. Rendered with the built-in [visualizer](#visualizing-episodes).*

---

## The question

Deicing fluid only protects an aircraft for a limited time (called its *holdover time* or HOT), and the clock starts when spraying finishes. At BUF, aircraft are deiced at the gate and still have 8–12 minutes of taxi, plus any runway queue, ahead of them. In snow, the cheap, fast fluid (Type I) often runs out before takeoff, so crews either spray the slower Type I + IV combination or risk sending the aircraft back for a second treatment.

A central deicing pad next to the runway shortens that last leg to a few minutes. DeiceBUF asks two questions:

1. **What does deicing at the gates cost, compared with a central pad?**
2. **Can learned multi-agent coordination win some of that back without changing the airport?**

---

## Results

All policies play the same 550 six-hour snow windows from the 2025–26 winter (`storms` preset: real weather, two crews). Comparisons are paired episode by episode, with 95% bootstrap confidence intervals over the 78 storm days.

| Policy | Departed (gates → pad) | Mean wheels-up delay (gates → pad) | On time at wheels-up, ≤ 15 min (gates → pad) |
|---|---|---|---|
| FCFS | 86.1% → 95.7% | 44.2 → 22.1 min | 33.6% → 60.9% |
| SSTF | 85.4% → 95.6% | 47.2 → 23.6 min | 32.0% → 59.4% |
| MAPPO (3 seeds, pooled) | 79.6% → 91.6% | 49.9 → 28.6 min | 28.4% → 59.3% |

*Wheels-up delay is takeoff time minus (scheduled departure + that gate's minimum taxi time), so it is measured the same way in both layouts. It is averaged over departed flights.*

**1. The pad wins for every policy.** For FCFS it adds 9.6 points of departures (95% CI 7.6 to 11.8) and cuts mean wheels-up delay by 22.1 minutes (−25.4 to −19.2). The mechanism is fluid choice: with a short leg to the runway, Type I alone covers the trip far more often. Type I's share of sprays rises from 56% to 86%, and holdover expiries fall from 1.54 to 0.62 per episode.

**2. Learned coordination does not close the gap.** MAPPO trails FCFS by 6.5 points of departures at the gates (−8.5 to −4.8) and by 4.1 at the pad (−6.6 to −1.9). The result holds across all three training seeds and on the harder `full` preset (−4.7 and −4.6 points). On the easy `simple` preset MAPPO ties FCFS. The fixed fluid rule that both heuristics share is hard to beat by learning timing and fluid choices from a shared reward.

**3. The pad's advantage depends on how fast crews can set up.** The pad stops beating the gates once crew setup per aircraft reaches about 10–12 minutes. For comparison, a crew's mean drive between gates is 8.7 minutes.

![Pad minus gate, by preset and policy](assets/gate_vs_pad.png)

![Pad timing sensitivity sweep](assets/pad_sweep.png)

---

## How it works

**Environment** (`envs/`)
- 1 tick = 1 minute; an episode is a 6-hour window (360 ticks) with 15–25 scheduled departures and at least 3 hours of snow.
- 1,409 windows from three winters. Training uses winters 2023–24 and 2024–25; evaluation uses the unseen 2025–26 winter.
- Each deicing crew is an agent. It sees 35 features: its own position and fluid tanks, the current weather and predicted holdover times, and up to five waiting aircraft (time to departure, drive time, size). It has 12 actions: wait, refill, or spray one of the five aircraft with Type I or Type I + IV. Illegal actions are masked.
- Holdover time is a budget that burns faster when the weather worsens. An aircraft whose holdover expires taxis back for a second treatment.
- The reward is shared by all crews: +100 per departure, −1 per minute of wheels-up delay (capped at −250), −200 per cancellation, −40 per holdover expiry, plus small costs for fluid and for aircraft left waiting.
- **Gate mode** models BUF today: crews drive between gates. **Pad mode** is the counterfactual: aircraft push back, taxi to a pad near the runway, and are deiced there. Its timings (pad-to-runway taxi, crew setup) are assumptions, so they are swept.

**Policies** (`agents/`)
- **FCFS** serves the aircraft that became ready first. **SSTF** serves the one with the least slack after drive and spray time. Both use the same fluid rule: Type I alone only when its predicted holdover covers the trip to the runway plus a 2-minute buffer.
- **MAPPO**, written from scratch in PyTorch:
  - a shared, masked actor (35 → 256 → 256 → 12) used by every crew;
  - a centralized critic on a 119-feature global state (CTDE);
  - GAE (γ 0.995, λ 0.95), clipped policy and value losses;
  - 16 parallel environments × one full episode per update, 1M environment steps per run.

**Evaluation**
- Every episode is seeded by its id, so all policies face identical storms.
- MAPPO is evaluated by sampling from its policy with a generator reseeded per episode, so results reproduce exactly.

---

## Quickstart

Requires Python 3.12+ (tested on 3.13).

```
pip install -r requirements.txt
```

Run every command from the repository root. Results are not tracked in git; the scripts below write them to `results/`. They **append** to `results/train.csv`, `eval.csv` and `sweep.csv`, and the analysis always uses the latest run of each configuration.

```
# 1. Heuristic baselines: FCFS and SSTF, every preset and layout, training and evaluation winters
python experiments/baselines_run.py --workers 4

# 2. Pad timing sweep (storms): pad-to-runway {2, 4, 6} x crew setup {1, 2, 4, 8, 12} min
python experiments/pad_sweep.py --workers 4

# 3. Train MAPPO: all 14 runs (roughly 7-9 min each on a CPU), or a single run
python experiments/mappo_train_runner.py
python experiments/train_mappo.py --preset storms --mode pad --seed 0 --steps 1000000

# 4. Evaluate trained runs on the 550 evaluation windows (about 2 min per run)
python experiments/eval_mappo.py

# 5. Summary tables and figures
python experiments/summarize.py --sweep --out results/summary_stats
python experiments/make_graphs.py
```

Using the environment directly:

```python
from envs.deice_env import DeiceBUF
from envs.env_config import EnvConfig

env = DeiceBUF(EnvConfig.storms(deice_mode="pad"))
obs, infos = env.reset(seed=1003, options={"episode_id": 1003})  # seed = episode id, as in the experiments
mask = infos["crew_0"]["action_mask"]  # 1 = legal action for crew 0
```

Presets: `simple` (pinned light snow), `storms` (real weather), `full` (adds crew breakdowns), plus `realistic` and `contended`, which are implemented but not part of the results above.

---

## Visualizing episodes

`visualizer/` replays one episode as an animated schematic of BUF: aircraft at the gates, deicing trucks, taxiing, the pad, the runway and the weather, with a running scoreboard. It only reads the environment and never changes it.

Videos need [ffmpeg](https://ffmpeg.org) on the `PATH` (on Windows: `winget install Gyan.FFmpeg`). Still frames need only `matplotlib`.

```
# 1. Record an episode (seed = episode id, so every recording of an episode plays the same storm)
python visualizer/episode_trace.py --preset storms --mode gate --policy fcfs --episode 1378
python visualizer/episode_trace.py --preset storms --mode pad --policy fcfs --episode 1378
python visualizer/episode_trace.py --preset storms --mode gate --policy mappo --run results/mappo/storms_gate_s1 --episode 1378

# 2. Still frames (PNG) at chosen minutes
python visualizer/render.py results/viz/traces/storms_gate_FCFSPolicy_ep1378.pkl.gz --tick 150 360

# 3. Video of one run (MP4, 1920x1080; the 6-hour episode plays in about 50 s)
python visualizer/make_video.py results/viz/traces/storms_gate_FCFSPolicy_ep1378.pkl.gz

# 4. Several runs of the same episode side by side
python visualizer/make_video.py results/viz/traces/storms_gate_FCFSPolicy_ep1378.pkl.gz results/viz/traces/storms_pad_FCFSPolicy_ep1378.pkl.gz
```

When `results/eval.csv` contains the same run, `episode_trace.py` checks the recording against it and prints `verify: OK` when they match.

| `make_video.py` option | Effect |
|---|---|
| `--ticks 120:240` | Render only minutes 120 to 240 |
| `--tps 7.5` | Playback speed in simulated minutes per second of video (default 7.5) |
| `--gif` | Write a GIF (960 px wide) instead of an MP4; add `--mp4` to get both |
| `--theme light` | Light colours instead of dark |
| `--titles "Gates" "Pad"` | Column titles for a side-by-side video |
| `--preview` | Quick half-size draft |

`compare.py` renders side-by-side still frames from the same trace arguments, plus `--tick`.

- **Schematic, not a map.** Gate order and spacing come from `data/travel_time/gate_distance.csv`, and every duration comes from the episode. Taxi routes, the pad and the runway are placed for legibility.
- **Side-by-side delay differs from `eval.csv`.** "Avg delay, all flights due" counts every flight past its target wheels-up time, including flights still on the ground. The `mean_wu_delay` column averages departed flights only. Single-run views show the `eval.csv` metric.

---

## Repository layout

| Path | Contents |
|---|---|
| `constants.py` | Every constant and file path in one place |
| `envs/` | The environment (`deice_env.py`), state and validator (`state.py`), observations, reward, presets (`env_config.py`), per-episode metrics recorder |
| `agents/` | FCFS and SSTF heuristics, the shared fluid rule, MAPPO (`mappo.py`) and its evaluation wrapper, and an early tabular Q-learning prototype |
| `experiments/` | Baseline runs, pad sweep, MAPPO training and evaluation, summary tables and figures |
| `analysis.py`, `graphs.py` | Shared analysis (pairing, day-level bootstrap, seed pooling) and plotting code |
| `visualizer/` | Episode recording, still frames and video rendering |
| `data/` | Input data and the scripts that built it |
| `assets/` | Images used in this README |

The tabular Q-learner (`agents/tabularQ.py`, `qlearning_policy.py`, `discretize_crew.py`, `experiments/train_qlearner.py`, `qlearner_run.py`) was an early prototype for checking the environment's dynamics. It is not part of the results, and its discretization was tuned to an earlier calibration of the environment.

---

## Data

| File | Source | Built by |
|---|---|---|
| `data/flight_schedule/flights_table.parquet`, `buf_flights.parquet`, `episode_index.parquet` | [BTS On-Time Performance](https://www.transtats.bts.gov) (marketing carrier), winters 2023–24 to 2025–26. Gates are assigned by carrier; taxi floors are the 20th percentile of observed taxi-out time | `flightData.py` |
| `data/weather_data/weather_table_2023_2026_snow_days.csv`, `wx_transition_matrix.csv` | KBUF ASOS/METAR observations from the [Iowa Environmental Mesonet](https://mesonet.agron.iastate.edu), graded into FAA snowfall intensities | `data_generator.py` (needs internet) |
| `data/hot_table/hot_table.csv` | FAA holdover time guidelines (Type I, Type IV), transcribed; the conservative low end of each range is used | By hand |
| `data/travel_time/gate_distance.csv` | Gate positions along the BUF terminal, from the airport terminal map | By hand; `travel_time.py` builds the drive-time matrix |

The processed files above are included. The raw BTS export (`all_flights.csv`, about 770 MB) is not. To rebuild the flight tables, download it from BTS into `data/flight_schedule/`, then build the weather table first, because the episode index depends on it:

```
python data/weather_data/data_generator.py
cd data/flight_schedule
python flightData.py
cd ../..
```

---

## Limitations

- **Two crews and a simplified airfield.** One active runway per episode, a FIFO runway queue, no pad bay limit, and no arrivals competing for taxiways.
- **Estimated parameters.** Spray times, fluid volumes, pad taxi and setup times, and runway separation in snow are estimates. The pad timings are swept above; the rest are documented in `constants.py`.
- **Inferred gates and aircraft sizes.** BTS data has neither, so gates are assigned by carrier, and an aircraft counts as regional when a regional airline operates the flight.
- **One learning setup.** The MAPPO result is for this reward, these observations and 1M training steps per run. It is not a claim that learned coordination cannot beat the heuristics.
