"""
Generates random grid outage events for the resiliance analysis stress test. First this file reads
processed/model_hourly.csv to connect an outage with a date, then processed/paramters.json is read
for the horison length. Running the file outputs processed/outage_events.csv which records one row 
per outage, and processed/outage_params.json.

Each run of the simulation is one possible 25-year future with the number of outages in the run
uniformly distributed between N_OUTAGES_RANGE (25-50). The duration of each outage is uniformly 
distributed between DURATION_RANGE_H (4-8 hours).

During an outage the grid connection delivers only (1 - OUTAGE_FRACTION) of its normal capacity.

"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "processed"

# below are the settings for each scenario, edit the necessary parameters before running

OUTAGE_FRACTION = 0.5   # share of grid capacity LOST during an outage (0.25, 0.5, 0.75, 1)
OUTAGE_BASIS = "gmax"   # the grid is limited to (1 - fraction) x G_max (grid limit) during the outage
N_RUNS = 200     # number of random 25-year futures to be generated for the simulation
N_OUTAGES_RANGE = (25, 50)   # outages per run over the whole horizon (uniform distributed)
DURATION_RANGE_H = (4, 8)    # hours per outage (uniform distributed)
MIN_GAP_H = 24   # to keep events independent
SEED = 332   # fixed seed
HOURS_PER_YEAR = 8760



# Parameters
def P(value, unit, source="PLACEHOLDER"):
    return {"value": value, "unit": unit, "source": source}


PARAMS = {
    "outage_fraction":         P(OUTAGE_FRACTION, "share of grid capacity lost", "scenario setting (manual)"),
    "outage_basis":            P(OUTAGE_BASIS, "-", "scenario setting (manual)"),
    "value_of_lost_load_VoLL": P(25.0, "$/kWh"), # value from cited source, see in report
    "n_runs":                  P(N_RUNS, "runs", "model decision"),
    "n_outages_range":         P(list(N_OUTAGES_RANGE), "outages per 25-yr run", "project scenario"),
    "duration_range_h":        P(list(DURATION_RANGE_H), "hours", "project scenario"),
    "min_gap_h":               P(MIN_GAP_H, "hours", "model decision"),
    "seed":                    P(SEED, "-", "model decision"), 
}

# Random Outage
def sample_run(rng, horizon):
    n = int(rng.integers(N_OUTAGES_RANGE[0], N_OUTAGES_RANGE[1] + 1))
    events, taken = [], []                  
    while len(events) < n:
        year = int(rng.integers(1, horizon + 1))
        dur = int(rng.integers(DURATION_RANGE_H[0], DURATION_RANGE_H[1] + 1))
        # ensures that any outage events don't fall between one year and the next
        start = int(rng.integers(0, HOURS_PER_YEAR - dur + 1))      
        g0 = (year - 1) * HOURS_PER_YEAR + start  
        g1 = g0 + dur
        # preventing outages from being too close together 
        if any(g0 < e1 + MIN_GAP_H and s0 < g1 + MIN_GAP_H for s0, e1 in taken):
            continue                                              
        taken.append((g0, g1))
        events.append((year, start, dur))
    return sorted(events)


def build_events(horizon, hourly):
    rng = np.random.default_rng(SEED)
    rows = []
    for run in range(N_RUNS):
        for k, (year, start, dur) in enumerate(sample_run(rng, horizon)):
            ts = hourly.loc[start, "timestamp"]
            rows.append({"run": run, "event": k, "year": year, "start_t": start, "month": ts.month,
                         "day": ts.day, "start_hour": ts.hour, "duration_h": dur})
    return pd.DataFrame(rows)


def check(ev, horizon):
    per_run = ev.groupby("run").agg(n=("event", "size"), hours=("duration_h", "sum"))
    print(f"runs: {N_RUNS}   outage fraction: {OUTAGE_FRACTION:.0%} of capacity ({OUTAGE_BASIS} basis)")
    print(f"outages per run:  min {per_run.n.min()}  mean {per_run.n.mean():.1f}  max {per_run.n.max()}"
          f"   (target uniform {N_OUTAGES_RANGE[0]}-{N_OUTAGES_RANGE[1]}, mean {np.mean(N_OUTAGES_RANGE):.1f})")
    print(f"duration (h):     min {ev.duration_h.min()}  mean {ev.duration_h.mean():.2f}  max {ev.duration_h.max()}"
          f"   (target uniform {DURATION_RANGE_H[0]}-{DURATION_RANGE_H[1]}, mean {np.mean(DURATION_RANGE_H):.1f})")
    print(f"outage hours per run: mean {per_run.hours.mean():.0f} of {horizon * HOURS_PER_YEAR:,} "
          f"({per_run.hours.mean() / (horizon * HOURS_PER_YEAR):.3%} of the horizon)")
    print("share of outages by month:", (ev.month.value_counts(normalize=True).sort_index() * 100).round(1).to_dict())



# Main
def main():
    assert 0 <= OUTAGE_FRACTION <= 1 and OUTAGE_BASIS in ("gmax", "demand")
    #reading horizon length from parameters.json
    with open(OUT_DIR / "parameters.json") as f:
        horizon = int(json.load(f)["horizon_years"]["value"])
    hourly = pd.read_csv(OUT_DIR / "model_hourly.csv", parse_dates=["timestamp"])
    assert len(hourly) == HOURS_PER_YEAR, "model_hourly.csv should have 8760 rows (run prepare_data.py first)"

    #generating the outages
    ev = build_events(horizon, hourly)
    #saving the results and writing it to the files below
    ev.to_csv(OUT_DIR / "outage_events.csv", index=False)
    with open(OUT_DIR / "outage_params.json", "w") as f:
        json.dump(PARAMS, f, indent=2)

    print(f"Saved outage_events.csv ({len(ev)} outages) and outage_params.json to {OUT_DIR}\n")
    check(ev, horizon)


if __name__ == "__main__":
    main()
