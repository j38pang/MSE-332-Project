"""
run_sensitivity.py -- STEP 1 of 2: solve the one-at-a-time sensitivity analysis for all three PV scenarios.
(STEP 2 is build_workbook.py, which turns the results into Excel.)

WHAT IT DOES
For every (parameter, level, PV scenario):
  1. start from a fresh deep copy of the BASE prepare_data.PARAMS (so every other parameter is at base),
  2. change that ONE parameter, re-derive the year-by-year arrays with prepare_data.derive_params,
  3. write parameters.json to a temp folder (which also holds copies of the rep_periods files) and solve
     microgrid_model with PV_SCENARIO and OBJECTIVE set.
The project's processed/ and results/ folders are never modified.

HOW TO RUN (from the project root; needs gurobipy with a licence, and processed/ already built by prepare_data.py)
  python "Sensitivity Analysis/run_sensitivity.py"          -> cost objective (default)
  python "Sensitivity Analysis/run_sensitivity.py" grid     -> grid objective
  python "Sensitivity Analysis/run_sensitivity.py" peak     -> peak objective
  An optional 2nd argument sets the temp folder for parameters.json and the Gurobi logs.

EXPECTED OUTPUT
  Files:    raw_results.json (cost), raw_results_grid.json or raw_results_peak.json, in this folder.
            Each holds 87 runs = 7 parameters x 4 changed levels x 3 PV scenarios (84) + 3 base runs.
  Console:  one line per newly solved run (objective value, MIP gap, solve time; "INFEASIBLE" when no plan was
            found), then "done". The counter goes to 105 because each base case is listed under all 7
            parameters, but it is only solved once per PV scenario.

RE-RUNNING: runs already in the JSON file are skipped, so an interrupted job can simply be restarted. If the model
or the base data changes, DELETE (or rename) the JSON file first, otherwise the old results are kept.
"""
# standard library
import copy
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

# ROOT = project folder; added to the import path so the model files there can be imported
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# third-party packages
import pandas as pd
from gurobipy import GRB

# project modules: the optimization model, and the input data/parameters
import microgrid_model as mm
import prepare_data as pdm

# HERE = this folder (results are saved here)
HERE = Path(__file__).resolve().parent
OBJECTIVES = ("cost", "grid", "peak")   # allowed values of the 1st command-line argument


def raw_path(objective="cost"):
    """Return the JSON results file for an objective.

    Input:  objective - "cost", "grid" or "peak"
    Output: Path, e.g. .../raw_results.json (cost) or .../raw_results_grid.json (grid)
    """
    return HERE / ("raw_results.json" if objective == "cost" else f"raw_results_{objective}.json")


# default results path (cost objective)
RAW = raw_path("cost")
# PV scenarios (solar capacity-factor years 1-3); every level is solved once for each
SCENARIOS = ["cf_y1", "cf_y2", "cf_y3"]

# TEST LEVELS: one entry per parameter. Edit this list to test other values.
# The key must match a key in prepare_data.PARAMS, and the "Base Case" value must equal its base value there.
# The labels are display text only; the model uses the numeric value. Labels are also part of the run names saved
# in the JSON, so renaming one makes its runs look new and they are solved again.
# (sheet name, parameter key, unit label, [(level label, value)]). Keep the label "Base Case" exactly as is.
# 7 uncertain parameters being tested with 4 different cases and compared to the base case
CASES = [
    ("Battery Module Cost", "battery_cost_year1", "$/module",
     [("0.75x", 159000), ("Base Case", 212000), ("1.25x", 265000), ("1.5x", 318000), ("2x", 424000)]),
    ("Grid Limit", "grid_max_G_max_kW", "kW",
     [("-2000", 20000.0), ("-1000", 21000.0), ("Base Case", 22000.0), ("+2000", 24000.0), ("+4000", 26000.0)]),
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
    """Write parameters.json with every parameter at base except (optionally) one.

    Inputs: tmp   - temp folder to write to
            key   - name of the parameter to change (None = keep everything at base)
            value - its new value
    Output: the parameter dictionary used (before the derived arrays are added).
            Side effect: creates/overwrites tmp/parameters.json.
    """
    # STEP 1: start from a fresh copy of the base values (deep copy, so BASE_PARAMS itself is never changed)
    params = copy.deepcopy(BASE_PARAMS)           # reset everything to base
    # STEP 2: replace the value of the one parameter being tested
    if key is not None:
        params[key]["value"] = value              # change exactly one parameter
    # STEP 3: recalculate the year-by-year arrays from the (changed) parameters with prepare_data.derive_params.
    # This is what carries some changes into the model:
    #   battery_cost_year1     -> battery cost per year   K_B,y   = K_B,1 x (1 + battery change)^(y-1)
    #   pv_cost_annual_change  -> PV cost per site/year   K_PV,a,y = K_PV,a,1 x (1 + PV change)^(y-1)
    # The other 5 tested parameters are read directly by the model (no derived array depends on them).
    full = {**params, **pdm.derive_params(params, HOURLY)}
    # STEP 4: save inputs + derived arrays as parameters.json, the file microgrid_model.py reads
    with open(tmp / "parameters.json", "w") as f:
        json.dump(full, f, indent=2)
    return params


def solve(tmp, scenario, log_path, objective="cost"):
    """Build and solve the model once, and collect the results.

    Inputs: tmp       - folder with parameters.json and the rep_periods files
            scenario  - "cf_y1", "cf_y2" or "cf_y3"
            log_path  - where Gurobi writes its log
            objective - "cost", "grid" or "peak"
    Output: dictionary of results.
      No plan found:  feasible=False, Z=None, obj=None, plus status and runtime_s
                      (status is Gurobi's code: 2 = optimal, 3 = infeasible, 9 = time limit).
      Plan found:     feasible=True, status, runtime_s, plus
        obj                objective value (cost: $ NPV; grid/peak: kWh over 25 years)
        Z                  total NPV cost of the plan ($), whichever objective was used
        gap / optimal      relative MIP gap reached / True if Gurobi stopped within the gap tolerance
        w_grid_kWh, w_peak_kWh   25-year grid energy: all hours / peak window only
        salvage            discounted end-of-horizon salvage value ($)
        total_PV_kW        PV at the end of the horizon, including the existing PV
        total_batt_bought  battery modules bought over the whole horizon (includes replacements)
        first_batt_year    first year with a battery purchase (None = never)
        sites              PV sites opened, e.g. "F C H"
        yearly             list with one dictionary per year (see rows below)
    """
    # STEP 1: point the model at the temp inputs, and select the scenario and objective
    mm.PROC = tmp
    mm.PV_SCENARIO = scenario
    mm.OBJECTIVE = objective
    # REP_FILE is chosen at import time in microgrid_model, so set it to match the objective
    mm.REP_FILE = "rep_periods_sequential.csv" if objective == "peak" else "rep_periods.csv"
    # STEP 2: load inputs and build the model (m = Gurobi model, v = decision variables, ex = cost/energy expressions)
    # d holds the inputs: w[p] = days rep day p stands for, D[(p,h)] = demand (kW), g = growth, x0 = existing PV, ...
    d = mm.load_inputs()
    m, v, ex = mm.build(d)
    m.Params.OutputFlag = 0   # no solver output on screen
    m.Params.LogFile = str(log_path)
    # STEP 3: solve (time limit 600 s and MIP gap 0.5% are set inside microgrid_model) and time it
    t0 = time.time()
    m.optimize()
    out = {"status": int(m.Status), "runtime_s": round(time.time() - t0, 1)}   # runtime in seconds
    # STEP 4: no plan found -> return early with empty results.
    # SolCount = number of feasible plans Gurobi found. 0 usually means infeasible (status 3), but it could also
    # mean the 600 s limit ran out before any plan was found (status 9); check "status" to tell them apart.
    if m.SolCount == 0:
        out["feasible"] = False
        out["Z"] = out["obj"] = None
        return out
    # STEP 5: helpers for reading the solution (.X = value of a variable in the best plan found)
    Y, A = d["years"], d["sites"]   # years, PV sites
    T = [(p, h) for p in d["periods"] for h in d["hours"]]   # every (representative day, hour) pair
    # W(f) = sum over rep days p and hours h of  w[p] x f(p, h)
    # Each hourly value is kW held for 1 hour (= kWh), and w[p] = days per year that rep day p stands for,
    # so W(...) turns hourly kW into a yearly total in kWh. Dividing by 1e3 below gives MWh.
    W = lambda f: sum(d["w"][p] * f(p, h) for p, h in T)   # weighted annual sum: w[p] = days per year that rep day p stands for

    # STEP 6: one row of results per year y = 1..25
    rows = []
    for y in Y:
        grow = (1 + d["g"]) ** (y - 1)   # demand growth factor for year y: (1 + g)^(y-1), = 1 in year 1
        rows.append({
            "year": y,
            # x[a,y]: PV kW bought at site a in year y; summed over all 11 sites
            "new_PV_kW": sum(v["x"][a, y].X for a in A),   # x: PV bought this year, all sites
            # total PV = existing x0 (60 kW) + X[y], where X[y] = all PV bought in years 1..y (never removed)
            "total_PV_kW": d["x0"] + v["X"][y].X,   # existing + all PV bought so far
            # z[a,y] is binary; "> 0.5" turns the solver's value (e.g. 0.9999999) into yes/no
            "sites_opened": " ".join(a for a in A if v["z"][a, y].X > 0.5),   # z: sites opened this year (blank = none)
            # n[y] is an integer; round() removes tiny solver error (e.g. 2.9999999 -> 3)
            "batt_bought": round(v["n"][y].X),   # n: modules bought this year
            # N[y] = modules bought in the last L = 15 years (years max(1, y-14)..y), i.e. still in service
            "batt_in_service": round(v["N"][y].X),   # modules still within their life
            # E[y] = e x sum of q[age] x n[j] over modules in service (e = 514 kWh/module, q = capacity left)
            "batt_energy_kWh": v["E"][y].X,   # usable storage after capacity fade (upper limit on SOC)
            # demand = W(D[p,h] x (1+g)^(y-1)) / 1e3  -> MWh (input data, not a decision)
            "demand_MWh": W(lambda p, h: d["D"][(p, h)] * grow) / 1e3,   # annual demand
            # yearly totals of the hourly operating variables, kWh / 1e3 -> MWh
            "grid_MWh": W(lambda p, h: v["G"][p, h, y].X) / 1e3,   # G: annual grid import
            "solar_used_MWh": W(lambda p, h: v["V"][p, h, y].X) / 1e3,   # V: annual solar used
            "batt_discharge_MWh": W(lambda p, h: v["Pdis"][p, h, y].X) / 1e3,   # Pdis: annual battery discharge
            # largest G over the rep-day hours (not weighted); at most the grid limit Gmax
            "grid_peak_kW": max(v["G"][(*t, y)].X for t in T),   # highest hourly grid import in the year
            # grid_cost[y] = sum over p, h of w[p] x price[p,h] x G[p,h,y]  ($, not discounted)
            "grid_cost_$": ex["grid_cost"][y].getValue(),   # annual grid energy cost (undiscounted)
        })

    # STEP 7: whole-horizon results
    # years with at least one battery purchase
    bought = [r["year"] for r in rows if r["batt_bought"] > 0]
    out.update(feasible=True,
               # obj = value of the objective that was minimised: Z ($) for cost, w_grid or w_peak (kWh) otherwise
               obj=m.ObjVal,
               # Z = sum over y of [yearly cost_y / (1 + r)^y] - salvage, with r = 4% and
               #     yearly cost_y = grid_cost_y + PV purchases (K_PV,a,y x x[a,y]) + site costs (F_a x z[a,y])
               #                     + battery purchases (K_B,y x n[y]) + PV O&M (o_PV x X[y]) + battery O&M (o_B x N[y])
               #     Calculated for every run, even when the objective is grid or peak (then it is not minimised).
               Z=ex["Z"].getValue(),
               # gap = |best plan found - best possible bound| / |best plan found|; at most 0.5% if solved in time
               gap=m.MIPGap,
               # w_grid = sum over y, p, h of w[p] x G[p,h,y]  (kWh over 25 years, not discounted)
               w_grid_kWh=ex["w_grid"].getValue(),
               # w_peak = same sum, but only Jun-Sep (rep days p = 5..8) and hours 16:00-19:00
               w_peak_kWh=ex["w_peak"].getValue(),
               # salvage = [sum of sigma_PV,y x K_PV,a,y x x[a,y] + sigma_B,y x K_B,y x n[y]] / (1 + r)^25
               #           (sigma = share of the purchase price left at the end of year 25, from derive_params)
               salvage=ex["salvage"].getValue(),
               optimal=(m.Status == GRB.OPTIMAL),   # True if Gurobi reached the 0.5% gap (status 2)
               total_PV_kW=rows[-1]["total_PV_kW"],   # total PV in year 25
               # all modules bought over 25 years, including replacements, so it can be above the 78 in service
               total_batt_bought=sum(r["batt_bought"] for r in rows),
               first_batt_year=bought[0] if bought else None,
               # every site opened in any year
               sites=" ".join(a for a in A if any(v["z"][a, y].X > 0.5 for y in Y)),
               yearly=rows)
    return out


def main():
    """Solve every case that is not saved yet, and save after each solve.

    Inputs: command-line arguments [cost|grid|peak] [tempdir]
    Output: raw_results[_<objective>].json in this folder, and one console line per new run.
    """
    # STEP 1: read the command-line arguments (default: cost objective, automatic temp folder)
    objective = sys.argv[1] if len(sys.argv) > 1 else "cost"
    assert objective in OBJECTIVES, f"objective must be one of {OBJECTIVES}"
    tmp = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(tempfile.mkdtemp(prefix=f"sens_{objective}_"))
    tmp.mkdir(parents=True, exist_ok=True)
    # STEP 2: copy the representative-day files to the temp folder; the originals are only read
    for f in ("rep_periods.csv", "rep_periods_sequential.csv"):
        shutil.copy(ROOT / "processed" / f, tmp / f)
    # STEP 3: load any results saved earlier, so those runs are skipped
    raw = raw_path(objective)
    results = json.loads(raw.read_text()) if raw.exists() else {}   # resume support

    # STEP 4: full job list: every parameter x level x PV scenario
    #   7 parameters x 5 levels x 3 scenarios = 105 entries; the base case appears under all 7 parameters
    #   but is the same run, so 7 x 4 x 3 + 3 = 87 distinct solves
    jobs = [(sheet, key, unit, lab, val, sc) for sheet, key, unit, levels in CASES
            for lab, val in levels for sc in SCENARIOS]
    # STEP 5: solve each job not saved yet
    for i, (sheet, key, unit, lab, val, sc) in enumerate(jobs, 1):
        # unique name of the run, e.g. "grid_max_G_max_kW|-1000|cf_y2" or "BASE|cf_y1"
        rid = f"BASE|{sc}" if lab == "Base Case" else f"{key}|{lab}|{sc}"   # base solved once per scenario
        if rid in results:
            continue
        # stop if a "Base Case" value in CASES no longer matches prepare_data.py
        assert lab != "Base Case" or BASE_PARAMS[key]["value"] == val, f"base value mismatch for {key}"
        params = write_params(tmp, key, val)   # change one parameter, all others at base
        # safety check: every other parameter must equal its base value
        # diff = list of parameters that differ from base; allowed: none (base run) or only the tested one
        diff = [k for k in BASE_PARAMS if params[k]["value"] != BASE_PARAMS[k]["value"]]
        assert diff in ([], [key]), f"unexpected changed params {diff}"
        r = solve(tmp, sc, tmp / f"{i:03d}.log", objective)   # one Gurobi log per run: <job number>.log
        # label the result with what was changed
        r.update(sheet=sheet, param=key, unit=unit, level=lab, value=val, scenario=sc)
        r["objective"] = objective
        results[rid] = r
        raw.write_text(json.dumps(results, indent=1))   # save after every run, so nothing is lost if stopped
        # formatting: progress line (objective, MIP gap, solve time)
        z = f"{r['obj']:,.0f}" if r["obj"] is not None else "INFEASIBLE"
        print(f"[{i}/{len(jobs)}] {objective} {sheet:28s} {lab:10s} {sc}  obj={z}  "
              f"gap={r.get('gap', float('nan')):.3%}  {r['runtime_s']}s", flush=True)

    # STEP 6: leave the temp parameters.json at base values
    write_params(tmp)   # leave temp params at base (project files were never touched)
    print("done")


# run main() only when this file is executed directly (build_workbook.py imports it without solving anything)
if __name__ == "__main__":
    main()
