"""
run_sensitivity.py -- one-at-a-time sensitivity analysis on the microgrid model for all three PV scenarios.

For every (parameter, level, PV scenario):
  1. start from a fresh deep copy of the BASE prepare_data.PARAMS (so every other parameter is at base),
  2. change that ONE parameter, re-derive the year-by-year arrays with prepare_data.derive_params,
  3. write parameters.json + rep_periods.csv to a temp folder and solve microgrid_model with PV_SCENARIO set.
The project's processed/ and results/ folders are never modified.

Output: raw_results[_<objective>].json (every run) -> build_workbook.py turns it into the Excel file.
Usage:  python "Sensitivity Analysis/run_sensitivity.py" [cost|grid|peak] [tempdir]
"""
import copy
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
from gurobipy import GRB

import microgrid_model as mm
import prepare_data as pdm

HERE = Path(__file__).resolve().parent
OBJECTIVES = ("cost", "grid", "peak")


def raw_path(objective="cost"):
    return HERE / ("raw_results.json" if objective == "cost" else f"raw_results_{objective}.json")


RAW = raw_path("cost")
SCENARIOS = ["cf_y1", "cf_y2", "cf_y3"]

# (sheet name, parameter key, unit label, [(level label, value)], base value)
CASES = [
    ("Battery Module Cost", "battery_cost_year1", "$/module",
     [("0.75x", 159000), ("Base Case", 212000), ("1.25x", 265000), ("1.5x", 318000), ("2x", 424000)]),
    ("Grid Limit", "grid_max_G_max_kW", "kW",
     [("-2000", 20000.0), ("-1000", 21000.0), ("Base Case", 22000.0), ("+4000", 24000.0), ("+6000", 26000.0)]),
    ("PV Maintenance Cost", "pv_om_per_kW_yr", "$/kW-yr",
     [("0.5x", 10.5), ("Base Case", 21), ("1.5x", 31.5), ("2x", 42), ("3x", 63)]),
    ("Battery Maintenance Cost", "battery_om_per_module_yr", "$/module-yr",
     [("0.5x", 2650), ("Base Case", 5300), ("2x", 10600), ("3x", 15900), ("5x", 26500)]),
    ("Battery Power", "battery_power_p_kW", "kW/module",
     [("0.5x", 62.5), ("0.75x", 94), ("Base Case", 125), ("1.5x", 188), ("2x", 250)]),
    ("Demand Growth Rate", "demand_growth_g", "1/yr",
     [("0%", 0.0), ("1%", 0.01), ("Base Case", 0.02), ("2.5%", 0.025), ("3%", 0.03)]),
    ("PV Annual Cost Change Rate", "pv_cost_annual_change", "1/yr",
     [("+2%", 0.02), ("Base Case", 0.0), ("-0.8%", -0.008), ("-3.3%", -0.033), ("-5.6%", -0.056)]),
]

BASE_PARAMS = copy.deepcopy(pdm.PARAMS)          # untouched reference copy
HOURLY = pd.read_csv(ROOT / "processed" / "model_hourly.csv")   # only used for derive_params' data summary


def write_params(tmp, key=None, value=None):
    params = copy.deepcopy(BASE_PARAMS)           # reset everything to base
    if key is not None:
        params[key]["value"] = value              # change exactly one parameter
    full = {**params, **pdm.derive_params(params, HOURLY)}
    with open(tmp / "parameters.json", "w") as f:
        json.dump(full, f, indent=2)
    return params


def solve(tmp, scenario, log_path, objective="cost"):
    mm.PROC = tmp
    mm.PV_SCENARIO = scenario
    mm.OBJECTIVE = objective
    # REP_FILE is chosen at import time in microgrid_model, so set it to match the objective
    mm.REP_FILE = "rep_periods_sequential.csv" if objective == "peak" else "rep_periods.csv"
    d = mm.load_inputs()
    m, v, ex = mm.build(d)
    m.Params.OutputFlag = 0
    m.Params.LogFile = str(log_path)
    t0 = time.time()
    m.optimize()
    out = {"status": int(m.Status), "runtime_s": round(time.time() - t0, 1)}
    if m.SolCount == 0:
        out["feasible"] = False
        out["Z"] = out["obj"] = None
        return out
    Y, A = d["years"], d["sites"]
    T = [(p, h) for p in d["periods"] for h in d["hours"]]
    W = lambda f: sum(d["w"][p] * f(p, h) for p, h in T)
    rows = []
    for y in Y:
        grow = (1 + d["g"]) ** (y - 1)
        rows.append({
            "year": y,
            "new_PV_kW": sum(v["x"][a, y].X for a in A),
            "total_PV_kW": d["x0"] + v["X"][y].X,
            "sites_opened": " ".join(a for a in A if v["z"][a, y].X > 0.5),
            "batt_bought": round(v["n"][y].X),
            "batt_in_service": round(v["N"][y].X),
            "batt_energy_kWh": v["E"][y].X,
            "demand_MWh": W(lambda p, h: d["D"][(p, h)] * grow) / 1e3,
            "grid_MWh": W(lambda p, h: v["G"][p, h, y].X) / 1e3,
            "solar_used_MWh": W(lambda p, h: v["V"][p, h, y].X) / 1e3,
            "batt_discharge_MWh": W(lambda p, h: v["Pdis"][p, h, y].X) / 1e3,
            "grid_peak_kW": max(v["G"][(*t, y)].X for t in T),
            "grid_cost_$": ex["grid_cost"][y].getValue(),
        })
    bought = [r["year"] for r in rows if r["batt_bought"] > 0]
    out.update(feasible=True, obj=m.ObjVal, Z=ex["Z"].getValue(), gap=m.MIPGap,
               w_grid_kWh=ex["w_grid"].getValue(), w_peak_kWh=ex["w_peak"].getValue(), salvage=ex["salvage"].getValue(),
               optimal=(m.Status == GRB.OPTIMAL),
               total_PV_kW=rows[-1]["total_PV_kW"], total_batt_bought=sum(r["batt_bought"] for r in rows),
               first_batt_year=bought[0] if bought else None,
               sites=" ".join(a for a in A if any(v["z"][a, y].X > 0.5 for y in Y)),
               yearly=rows)
    return out


def main():
    objective = sys.argv[1] if len(sys.argv) > 1 else "cost"
    assert objective in OBJECTIVES, f"objective must be one of {OBJECTIVES}"
    tmp = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(tempfile.mkdtemp(prefix=f"sens_{objective}_"))
    tmp.mkdir(parents=True, exist_ok=True)
    for f in ("rep_periods.csv", "rep_periods_sequential.csv"):
        shutil.copy(ROOT / "processed" / f, tmp / f)
    raw = raw_path(objective)
    results = json.loads(raw.read_text()) if raw.exists() else {}   # resume support

    jobs = [(sheet, key, unit, lab, val, sc) for sheet, key, unit, levels in CASES
            for lab, val in levels for sc in SCENARIOS]
    for i, (sheet, key, unit, lab, val, sc) in enumerate(jobs, 1):
        rid = f"BASE|{sc}" if lab == "Base Case" else f"{key}|{lab}|{sc}"   # base solved once per scenario
        if rid in results:
            continue
        assert lab != "Base Case" or BASE_PARAMS[key]["value"] == val, f"base value mismatch for {key}"
        params = write_params(tmp, key, val)
        # safety check: every other parameter must equal its base value
        diff = [k for k in BASE_PARAMS if params[k]["value"] != BASE_PARAMS[k]["value"]]
        assert diff in ([], [key]), f"unexpected changed params {diff}"
        r = solve(tmp, sc, tmp / f"{i:03d}.log", objective)
        r.update(sheet=sheet, param=key, unit=unit, level=lab, value=val, scenario=sc)
        r["objective"] = objective
        results[rid] = r
        raw.write_text(json.dumps(results, indent=1))
        z = f"{r['obj']:,.0f}" if r["obj"] is not None else "INFEASIBLE"
        print(f"[{i}/{len(jobs)}] {objective} {sheet:28s} {lab:10s} {sc}  obj={z}  "
              f"gap={r.get('gap', float('nan')):.3%}  {r['runtime_s']}s", flush=True)

    write_params(tmp)   # leave temp params at base (project files were never touched)
    print("done")


if __name__ == "__main__":
    main()
