"""
microgrid_model.py.

Time resolution: the 12 representative days in processed/rep_periods.csv (24 h each, `weight` = number of
real days each one stands for, weights sum to 365). Every hourly sum over the year becomes
    sum_t f_t  ->  sum_p weight_p * sum_h f_{p,h}
The battery state of charge is cyclic within each representative day (SOC at the end of hour 23 = SOC
before hour 0).
"""
import json
from pathlib import Path

import gurobipy as gp
import numpy as np
import pandas as pd
from gurobipy import GRB

# CONFIG
ROOT = Path(__file__).resolve().parent
PROC = ROOT / "processed"
OUT = ROOT / "results"

PV_SCENARIO = "cf_y3"          # "cf_y1" / "cf_y2" / "cf_y3"
OBJECTIVE = "cost"            # "cost" = min NPV cost (Z);  "grid" = min total grid energy;  "peak" = min grid draw in the summer window
PEAK_MONTHS = [6, 7, 8, 9]    # June-September
PEAK_HOURS = list(range(16, 19))   # hour-start 14..19 = 2pm-7pm
REP_FILE = "rep_periods_sequential.csv" if OBJECTIVE == "peak" else "rep_periods.csv" # select prepresentative days 

TIME_LIMIT_S = 600
MIP_GAP = 0.005



# Load DATA
def load_inputs():

    # Read parameters from parameters.json
    with open(PROC / "parameters.json") as f:
        raw = json.load(f)
    prm = {k: v["value"] for k, v in raw.items()}

    # Read representative days
    rep = pd.read_csv(PROC / REP_FILE) 

    H = int(prm["horizon_years"])
    years = list(range(1, H + 1))
    sites = list(prm["pv_site_capacity_C_a_kW"].keys())
    periods = sorted(int(p) for p in rep["p"].unique())

    # Align representative days and months for peak model
    if OBJECTIVE == "peak":
        assert len(periods) == 12
    peak_periods = [mth - 1 for mth in PEAK_MONTHS]   
    hours = list(range(24))

    # Create dictionary of data from parameters
    rep = rep.set_index(["p", "h"]).sort_index()
    cf = rep[PV_SCENARIO]
    KB = prm["battery_cost_K_B_y"]
    d = dict(
        years=years, sites=sites, periods=periods, hours=hours, H_full=int(prm["horizon_years"]),
        w={p: float(rep.loc[(p, 0), "weight"]) for p in periods},
        D={(p, h): float(rep.loc[(p, h), "demand_kw"]) for p in periods for h in hours},
        CF={(p, h): float(cf.loc[(p, h)]) for p in periods for h in hours},
        c={(p, h): float(rep.loc[(p, h), "price_per_kwh"]) for p in periods for h in hours},
        g=prm["demand_growth_g"], r=prm["discount_rate_r"], Gmax=prm["grid_max_G_max_kW"], x0=prm["pv_existing_x0_kW"],
        C=prm["pv_site_capacity_C_a_kW"], F=prm["pv_site_fixed_cost_F_a"],
        KPV={a: prm["pv_cost_K_PV_a_y"][a] for a in sites},
        oPV=prm["pv_om_per_kW_yr"],
        e=prm["battery_energy_e_kWh"], pB=prm["battery_power_p_kW"], Nmax=prm["battery_max_modules_N_max"],
        mc=prm["battery_charge_eff_mc"], md=prm["battery_discharge_eff_md"],
        L=int(prm["battery_life_L_years"]), q=prm["battery_capacity_share_q_s"],
        KB=KB, oB=prm["battery_om_per_module_yr"],
        sPV=prm["pv_salvage_sigma_PV_y"], sB=prm["battery_salvage_sigma_B_y"],
        peak_periods=peak_periods, peak_hours=PEAK_HOURS,
    )

    # Assert representative day weights equal 365
    assert abs(sum(d["w"].values()) - 365) < 1e-6, "representative-day weights should sum to 365"
    return d


# MODEL
def build(d):

    # Define indicies
    Y, A, Pp, Hh = d["years"], d["sites"], d["periods"], d["hours"]
    T = [(p, h) for p in Pp for h in Hh]
    L, H = d["L"], d["H_full"]

    # Initialize model
    m = gp.Model("UW_microgrid")

    # decision variables for infrastructure decsions
    x = m.addVars(A, Y, lb=0, name="x")  # PV kW bought at site a in year y
    z = m.addVars(A, Y, vtype=GRB.BINARY, name="z")  # site a opened in year y
    n = m.addVars(Y, lb=0, ub=d["Nmax"], vtype=GRB.INTEGER, name="n")  # battery modules bought in year y
    
    # operating variables (every rep hour, every year)
    G = m.addVars(T, Y, lb=0, ub=d["Gmax"], name="G") # grid import kW (upper bound = grid connection limit)
    V = m.addVars(T, Y, lb=0, name="V")   # solar used kW
    Pch = m.addVars(T, Y, lb=0, name="Pch") # battery charge rate
    Pdis = m.addVars(T, Y, lb=0, name="Pdis") # battery discharge rate
    SOC = m.addVars(T, Y, lb=0, name="SOC") # kWh at the end of hour h

    # capacity bookkeeping
    X = m.addVars(Y, lb=0, name="X")  # cumulative new PV kW
    N = m.addVars(Y, lb=0, name="N")  # battery modules in service
    E = m.addVars(Y, lb=0, name="E")  # faded battery energy capacity kWh

    # Calculate the number of active batteries for each year. 
    alive = {y: [j for j in Y if max(1, y - L + 1) <= j <= y] for y in Y}

    for y in Y:
        # Cumulative PV bought up to year y 
        m.addConstr(X[y] == gp.quicksum(x[a, j] for a in A for j in Y if j <= y), name=f"Xdef[{y}]") 
        # Number of active battery modules
        m.addConstr(N[y] == gp.quicksum(n[j] for j in alive[y]), name=f"Ndef[{y}]")
        # Battery capacity of active modules
        m.addConstr(E[y] == d["e"] * gp.quicksum(d["q"][y - j] * n[j] for j in alive[y]), name=f"Edef[{y}]")
        # Define maximum number of active batteries
        m.addConstr(N[y] <= d["Nmax"], name=f"Nmax[{y}]")

    # PV site opening and area limits, report
    for a in A:
        Ca = d["C"][a]
        # Total pv installed at site a cannot exceed maximum capacity
        m.addConstr(x.sum(a, "*") <= Ca * z.sum(a, "*"), name=f"siteArea[{a}]")   
        # Each site can only be opened once      
        m.addConstr(z.sum(a, "*") <= 1, name=f"openOnce[{a}]")      
        # The pv installed cannot exceed the area limit           
        for y in Y:
            rhs = Ca * z[a, y]
            m.addConstr(x[a, y] <= rhs, name=f"siteOpen[{a},{y}]")

    # hourly operation
    for y in Y:
        grow = (1 + d["g"]) ** (y - 1) # demand growth

        # For each hour in each representative day
        for p in Pp:
            for h in Hh:
                t = (p, h)

                # Energy balance constraint
                m.addConstr(G[(*t, y)] + V[(*t, y)] + Pdis[(*t, y)] == d["D"][t] * grow + Pch[(*t, y)], name=f"bal[{p},{h},{y}]")

                # PV energy availability constraint
                m.addConstr(V[(*t, y)] <= d["CF"][t] * (d["x0"] + X[y]), name=f"pvAvail[{p},{h},{y}]")
                prev = (p, 23) if h == 0 else (p, h - 1) # cyclic within the rep day

                # Battery SOC constraint
                m.addConstr(SOC[(*t, y)] == SOC[(*prev, y)] + d["mc"] * Pch[(*t, y)] - Pdis[(*t, y)] / d["md"],
                            name=f"soc[{p},{h},{y}]")

                # Battery charge limit
                m.addConstr(SOC[(*t, y)] <= E[y], name=f"socMax[{p},{h},{y}]")

                # Battery charge and discharge power limit
                m.addConstr(Pch[(*t, y)] <= d["pB"] * N[y], name=f"chMax[{p},{h},{y}]")
                m.addConstr(Pdis[(*t, y)] <= d["pB"] * N[y], name=f"disMax[{p},{h},{y}]")

    # objectives
    disc = {y: 1 / (1 + d["r"]) ** y for y in Y} # Discount factor for year y

    # Grid energy draw cost
    grid_cost = {y: gp.quicksum(d["w"][p] * d["c"][(p, h)] * G[p, h, y] for p in Pp for h in Hh) for y in Y}
    yearly = {y: grid_cost[y]
                 + gp.quicksum(d["KPV"][a][y - 1] * x[a, y] + d["F"][a] * z[a, y] for a in A) # PV costs
                 + d["KB"][y - 1] * n[y] # battery costs
                 + d["oPV"] * X[y] + d["oB"] * N[y] for y in Y} # Operation and mainenance costs
    
    # salvage value
    salvage = (1 / (1 + d["r"]) ** H) * gp.quicksum(
        d["sPV"][y - 1] * d["KPV"][a][y - 1] * x[a, y] for a in A for y in Y) + \
        (1 / (1 + d["r"]) ** H) * gp.quicksum(d["sB"][y - 1] * d["KB"][y - 1] * n[y] for y in Y)

    # Min cost objective function
    Z = gp.quicksum(disc[y] * yearly[y] for y in Y) - salvage
    # Min grid draw objective function
    w_grid = gp.quicksum(d["w"][p] * G[p, h, y] for p in Pp for h in Hh for y in Y)
    # Min peak draw objective function
    w_peak = gp.quicksum(d["w"][p] * G[p, h, y] for p in d["peak_periods"] for h in d["peak_hours"] for y in Y)   # kWh drawn in the window, all 25 yrs

    # Set objective function based on config
    m.setObjective({"cost": Z, "grid": w_grid, "peak": w_peak}[OBJECTIVE], GRB.MINIMIZE)
    m.Params.TimeLimit, m.Params.MIPGap = TIME_LIMIT_S, MIP_GAP

    v = dict(x=x, z=z, n=n, G=G, V=V, Pch=Pch, Pdis=Pdis, SOC=SOC, X=X, N=N, E=E)
    exprs = dict(Z=Z, w_grid=w_grid, w_peak=w_peak, grid_cost=grid_cost, salvage=salvage)
    return m, v, exprs


# Results and validation
def report(m, v, ex, d):
    # Report if the model is infeasible
    if m.SolCount == 0:
        print(f"No solution (status {m.Status}).")
        if m.Status == GRB.INFEASIBLE:
            m.computeIIS(); m.write(str(OUT / "infeasible.ilp"))
            print("IIS written to results/infeasible.ilp")
        return

    # Create timesteps
    Y, A, Pp, Hh = d["years"], d["sites"], d["periods"], d["hours"]
    T = [(p, h) for p in Pp for h in Hh]
    W = lambda f: sum(d["w"][p] * f(p, h) for p, h in T) # annual total from rep days

    rows = []
    # Yearly summary table: one row per year of the planning horizon
    for y in Y:
        grow = (1 + d["g"]) ** (y - 1) # Demand growth factor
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
    res = pd.DataFrame(rows)

    # validation (energy balance, SOC limits, power limits, grid limit)
    tol = 1e-4
    bal = max(abs(v["G"][(*t, y)].X + v["V"][(*t, y)].X + v["Pdis"][(*t, y)].X
                  - d["D"][t] * (1 + d["g"]) ** (y - 1) - v["Pch"][(*t, y)].X) for t in T for y in Y)
    socx = max(v["SOC"][(*t, y)].X - v["E"][y].X for t in T for y in Y)
    pwr = max(max(v["Pch"][(*t, y)].X, v["Pdis"][(*t, y)].X) - d["pB"] * v["N"][y].X for t in T for y in Y)
    grid = max(v["G"][(*t, y)].X for t in T for y in Y) - d["Gmax"]
    simul = sum(1 for t in T for y in Y if v["Pch"][(*t, y)].X > 1 and v["Pdis"][(*t, y)].X > 1)

    # Write output to files
    OUT.mkdir(exist_ok=True)
    # yearly summary of horizon results
    res.to_csv(OUT / "yearly_results.csv", index=False)

    # PV site decsions
    pd.DataFrame([{"site": a, "year_opened": next((y for y in Y if v["z"][a, y].X > 0.5), None),
                   "PV_kW": sum(v["x"][a, y].X for y in Y), "capacity_kW": d["C"][a]} for a in A]
                 ).to_csv(OUT / "pv_sites.csv", index=False)
    
    # one year of rep-day dispatch (year 1 and final year) for storage-trajectory plots
    disp = [{"year": y, "p": p, "h": h, "weight": d["w"][p],
             "demand_kW": d["D"][(p, h)] * (1 + d["g"]) ** (y - 1), "grid_kW": v["G"][p, h, y].X,
             "solar_kW": v["V"][p, h, y].X, "charge_kW": v["Pch"][p, h, y].X,
             "discharge_kW": v["Pdis"][p, h, y].X, "SOC_kWh": v["SOC"][p, h, y].X}
            for y in (Y[0], Y[-1]) for p, h in T]
    pd.DataFrame(disp).to_csv(OUT / "dispatch_first_last_year.csv", index=False)

    # battery state of charge in every rep hour of every year (read by stress_test.py for the SOC when an outage hits).
    if REP_FILE == "rep_periods.csv":
        pd.DataFrame([{"year": y, "p": p, "h": h, "SOC_kWh": v["SOC"][p, h, y].X, "E_kWh": v["E"][y].X}
                      for y in Y for p, h in T]).to_csv(OUT / "soc_all_years.csv", index=False)
    
    # Print results to terminal
    pd.set_option("display.width", 200)
    print(f"\nObjective ({OBJECTIVE}): {m.ObjVal:,.0f}   gap {m.MIPGap:.3%}   runtime {m.Runtime:.1f}s")
    print(f"Total NPV cost Z = ${ex['Z'].getValue():,.0f}  (salvage credit ${ex['salvage'].getValue():,.0f})")
    print(f"Total grid energy over horizon = {ex['w_grid'].getValue() / 1e6:,.1f} GWh\n")
    print(f"Grid energy in Jun-Sep 2-7pm window over horizon = {ex['w_peak'].getValue() / 1e6:,.2f} GWh")
    print(res.round(1).to_string(index=False))
    print("\nValidation (should all be ~0 or negative):")
    print(f"  max energy-balance residual   {bal:.2e} kW")
    print(f"  max SOC above capacity        {socx:.2e} kWh")
    print(f"  max power above battery limit {pwr:.2e} kW")
    print(f"  max grid above connection     {grid:.2e} kW")
    print(f"  hours charging & discharging at once: {simul}")
    print(f"\nWrote yearly_results.csv, pv_sites.csv, dispatch_first_last_year.csv"
          f"{', soc_all_years.csv' if REP_FILE == 'rep_periods.csv' else ''} to {OUT}")
    assert bal < tol and socx < tol and pwr < tol and grid < tol, "validation failed"


def main():
    # load parameter data
    d = load_inputs()

    # Build and run the model
    m, v, ex = build(d)
    m.optimize()

    # Output results
    OUT.mkdir(exist_ok=True)
    report(m, v, ex, d)


if __name__ == "__main__":
    main()
