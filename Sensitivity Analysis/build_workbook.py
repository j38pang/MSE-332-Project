"""
build_workbook.py -- turn raw_results[_<objective>].json (from run_sensitivity.py) into the sensitivity Excel workbook.
Usage:  python "Sensitivity Analysis/build_workbook.py" [cost|grid|peak] [output.xlsx]
"""
import json
import sys
from pathlib import Path

from openpyxl import Workbook
from openpyxl.chart import BarChart, Reference, ScatterChart, Series
from openpyxl.chart.marker import Marker
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_sensitivity import CASES, OBJECTIVES, SCENARIOS, mm, raw_path  # noqa: E402

HERE = Path(__file__).resolve().parent
OBJECTIVE = sys.argv[1] if len(sys.argv) > 1 else "cost"
assert OBJECTIVE in OBJECTIVES, f"objective must be one of {OBJECTIVES}"

h0, h1 = mm.PEAK_HOURS[0], mm.PEAK_HOURS[-1] + 1
months = "-".join(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"][m - 1]
                  for m in (mm.PEAK_MONTHS[0], mm.PEAK_MONTHS[-1]))
WINDOW = f"{months}, {h0}:00-{h1}:00"

# key = field in raw results; scale converts it to the unit written in the cells
CFG = {
    "cost": dict(key="Z", short="Z", name="Total NPV cost Z", unit="$", scale=1, fmt='"$"#,##0',
                 chart_div=1e6, chart_unit="$M, NPV", out="Sensitivity Analysis - All PV Scenarios.xlsx"),
    "grid": dict(key="obj", short="Grid energy", name="Total grid energy over 25 years", unit="GWh", scale=1e-6,
                 fmt='#,##0.000', chart_div=1, chart_unit="GWh", out="Sensitivity Analysis - Grid Objective.xlsx"),
    "peak": dict(key="obj", short="Peak-window grid energy", name=f"Grid energy in the {WINDOW} window over 25 years",
                 unit="GWh", scale=1e-6, fmt='#,##0.000', chart_div=1, chart_unit="GWh",
                 out="Sensitivity Analysis - Peak Objective.xlsx"),
}[OBJECTIVE]
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / CFG["out"]
SHORT, UNIT, FMT = CFG["short"], CFG["unit"], CFG["fmt"]

SERIES_COLOR = {"cf_y1": "257DE0", "cf_y2": "F47230", "cf_y3": "00B894"}   # fixed categorical order
SERIES_MARKER = {"cf_y1": "circle", "cf_y2": "square", "cf_y3": "triangle"}
HDR = PatternFill("solid", fgColor="1F3864")
BASEFILL = PatternFill("solid", fgColor="FFF2CC")
HFONT = Font(bold=True, color="FFFFFF")
THIN = Border(bottom=Side(style="thin", color="BFBFBF"))
MONEY = '"$"#,##0'
PCT = '0.000%'

res = json.loads(raw_path(OBJECTIVE).read_text())


def run(key, lab, sc):
    return res.get(f"BASE|{sc}" if lab == "Base Case" else f"{key}|{lab}|{sc}")


def metric(x):
    v = x[CFG["key"]] * CFG["scale"]
    return round(v) if UNIT == "$" else round(v, 6)


def header(ws, row, labels, col=1):
    for j, t in enumerate(labels):
        c = ws.cell(row, col + j, t)
        c.fill, c.font = HDR, HFONT
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)


def fmt_val(key, v):
    return f"{v:.1%}" if key in ("demand_growth_g", "pv_cost_annual_change") else f"{v:,g}"


def du(s):   # unit suffix for a delta column
    return f"({UNIT})"


wb = Workbook()
summary = wb.active
summary.title = "Summary"
summary_rows = []
detail_rows = []
extra = [] if OBJECTIVE == "cost" else [f"Cost Z of this plan {s} ($)" for s in SCENARIOS]

for sheet, key, unit, levels in CASES:
    ws = wb.create_sheet(sheet[:31])
    lv = sorted(levels, key=lambda t: t[1])            # ascending parameter value (x-axis order)
    base_val = next(v for l, v in levels if l == "Base Case")
    ws["A1"] = (f"{sheet}  ({key}, {unit})  -  base case = {fmt_val(key, base_val)}   |   "
                f"objective: {CFG['name']} ({UNIT})")
    ws["A1"].font = Font(bold=True, size=14)
    ws["A2"] = (f"One-at-a-time: only this parameter changes; all others at base. Change in {SHORT} is measured "
                "against the base case of the SAME PV scenario. Yellow = base case.")
    ws["A2"].font = Font(italic=True, color="666666")

    cols = (["Level of change", f"Value ({unit})"]
            + [f"{SHORT} {s} ({UNIT})" for s in SCENARIOS]
            + [f"Δ{SHORT} {s} {du(s)}" for s in SCENARIOS]
            + [f"Δ{SHORT} {s} (%)" for s in SCENARIOS]
            + [f"Batteries bought {s}" for s in SCENARIOS]
            + [f"First battery year {s}" for s in SCENARIOS]
            + [f"Total PV kW {s}" for s in SCENARIOS]
            + [f"MIP gap {s}" for s in SCENARIOS]
            + extra)
    header(ws, 4, cols)
    r0 = 5
    base_row = r0 + [l for l, _ in lv].index("Base Case")
    for i, (lab, val) in enumerate(lv):
        r = r0 + i
        ws.cell(r, 1, lab)
        ws.cell(r, 2, val).number_format = '0.0%' if key in ("demand_growth_g", "pv_cost_annual_change") else '#,##0.##'
        for j, sc in enumerate(SCENARIOS):
            x = run(key, lab, sc) or {}
            zc = ws.cell(r, 3 + j)
            if x.get("feasible"):
                zc.value, zc.number_format = metric(x), FMT
            else:
                zc.value = "Infeasible" if x else "not run"
            zl = get_column_letter(3 + j)
            ref = f"{zl}{r}", f"{zl}${base_row}"
            ws.cell(r, 6 + j, f'=IF(ISNUMBER({ref[0]}),{ref[0]}-{ref[1]},"n/a")').number_format = FMT
            ws.cell(r, 9 + j, f'=IF(ISNUMBER({ref[0]}),({ref[0]}-{ref[1]})/{ref[1]},"n/a")').number_format = PCT
            if x.get("feasible"):
                ws.cell(r, 12 + j, x["total_batt_bought"])
                ws.cell(r, 15 + j, x["first_batt_year"] or "never")
                ws.cell(r, 18 + j, round(x["total_PV_kW"])).number_format = '#,##0'
                ws.cell(r, 21 + j, x["gap"]).number_format = '0.00%'
                if extra:
                    ws.cell(r, 24 + j, round(x["Z"])).number_format = MONEY
                for yr in x["yearly"]:
                    detail_rows.append([sheet, lab, val, sc, metric(x), round(x["Z"])] + list(yr.values()))
            else:
                for c in (12, 15, 18, 21) + ((24,) if extra else ()):
                    ws.cell(r, c + j, "n/a")
        for c in range(1, len(cols) + 1):
            ws.cell(r, c).border = THIN
            if lab == "Base Case":
                ws.cell(r, c).fill = BASEFILL
    last = r0 + len(lv) - 1

    # chart data helper (#N/A for infeasible so the point is skipped, not plotted at 0)
    hc = len(cols) + 2
    ws.cell(4, hc, "Chart data").font = Font(bold=True, color="666666")
    for j, sc in enumerate(SCENARIOS):
        ws.cell(4, hc + 1 + j, f"{SHORT} {sc} ({CFG['chart_unit']})").font = Font(color="666666")
    for i in range(len(lv)):
        r = r0 + i
        ws.cell(r, hc, f"=B{r}")
        for j in range(3):
            zl = get_column_letter(3 + j)
            ws.cell(r, hc + 1 + j,
                    f"=IF(ISNUMBER({zl}{r}),{zl}{r}/{CFG['chart_div']:g},NA())").number_format = '0.000'

    ch = ScatterChart()
    ch.title = f"{SHORT} vs {sheet}"
    ch.style = 13
    ch.x_axis.title = f"{sheet} ({unit})"
    ch.y_axis.title = f"{SHORT} ({CFG['chart_unit']})"
    ch.x_axis.number_format = '0.0%' if key in ("demand_growth_g", "pv_cost_annual_change") else '#,##0.##'
    ch.y_axis.number_format = '#,##0.0'
    ch.x_axis.majorGridlines = None
    ch.x_axis.delete = False
    ch.y_axis.delete = False
    ch.legend.position = "b"
    xref = Reference(ws, min_col=hc, min_row=r0, max_row=last)
    for j, sc in enumerate(SCENARIOS):
        yref = Reference(ws, min_col=hc + 1 + j, min_row=4, max_row=last)
        s = Series(yref, xref, title_from_data=True)
        s.marker = Marker(symbol=SERIES_MARKER[sc], size=8)
        s.marker.graphicalProperties.solidFill = SERIES_COLOR[sc]
        s.marker.graphicalProperties.line.solidFill = SERIES_COLOR[sc]
        s.graphicalProperties.line.solidFill = SERIES_COLOR[sc]
        s.graphicalProperties.line.width = 22000   # ~1.75pt
        s.smooth = False
        ch.series.append(s)
    ch.height, ch.width = 9.5, 18
    ws.add_chart(ch, f"A{last + 3}")

    for c in range(1, len(cols) + 5):
        ws.column_dimensions[get_column_letter(c)].width = 15
    ws.column_dimensions["A"].width = 16
    ws.row_dimensions[4].height = 45
    ws.freeze_panes = "C5"

    # summary: among NON-base, feasible levels -> smallest and largest |Δ|
    for sc in SCENARIOS:
        b = metric(run(key, "Base Case", sc))
        pts, infeasible = [], []
        for lab, val in levels:
            if lab == "Base Case":
                continue
            x = run(key, lab, sc)
            if x and x.get("feasible"):
                v = metric(x)
                pts.append((lab, val, v - b, (v - b) / b))
            else:
                infeasible.append(lab)
        lo = min(pts, key=lambda t: abs(t[2])) if pts else None
        hi = max(pts, key=lambda t: abs(t[2])) if pts else None
        if hi and abs(hi[3]) < 1e-7:                    # every level gives the same objective -> no winner
            lo = hi = ("no change (all levels)", None, 0, 0)
        summary_rows.append([sheet, sc, b,
                             lo[0] if lo else "-", lo[2] if lo else None, lo[3] if lo else None,
                             hi[0] if hi else "-", hi[2] if hi else None, hi[3] if hi else None,
                             (max(p[3] for p in pts + [(0, 0, 0, 0)]) - min(p[3] for p in pts + [(0, 0, 0, 0)]))
                             if pts else None,
                             ", ".join(infeasible) or "none"])

# ---------------- Summary sheet ----------------
ws = summary
ws["A1"] = f"Sensitivity Analysis Summary - objective: {CFG['name']} ({UNIT}), PV scenarios cf_y1, cf_y2, cf_y3"
ws["A1"].font = Font(bold=True, size=14)
ws["A2"] = (f"Lowest / highest change = the non-base level with the smallest / largest |Δ{SHORT}| vs the base case of "
            "the same PV scenario (infeasible levels excluded). Sign shows direction (+ = objective goes up).")
ws["A2"].font = Font(italic=True, color="666666")
cols = ["Parameter", "PV scenario", f"Base {SHORT} ({UNIT})", "Lowest-change level", f"Lowest Δ ({UNIT})",
        "Lowest Δ (%)", "Highest-change level", f"Highest Δ ({UNIT})", "Highest Δ (%)",
        "Swing: max %Δ − min %Δ (incl. base 0)", "Infeasible levels"]
header(ws, 4, cols)
for i, row in enumerate(summary_rows):
    r = 5 + i
    for j, v in enumerate(row):
        c = ws.cell(r, 1 + j, v)
        c.border = THIN
        if j in (2, 4, 7):
            c.number_format = FMT
        if j in (5, 8, 9):
            c.number_format = PCT
    if row[1] == "cf_y1" and i:
        for j in range(len(cols)):
            ws.cell(r, 1 + j).border = Border(top=Side(style="medium", color="1F3864"), bottom=THIN.bottom)
for j, w in enumerate([28, 12, 16, 18, 15, 13, 18, 15, 13, 20, 22]):
    ws.column_dimensions[get_column_letter(1 + j)].width = w
ws.row_dimensions[4].height = 45
ws.freeze_panes = "A5"

sr = 5 + len(summary_rows) + 2
ws.cell(sr, 1, "Largest |%Δ| per parameter (chart data)").font = Font(bold=True)
header(ws, sr + 1, ["Parameter"] + SCENARIOS)
for i, (sheet, *_rest) in enumerate(CASES):
    ws.cell(sr + 2 + i, 1, sheet)
    for j, sc in enumerate(SCENARIOS):
        row = next(rw for rw in summary_rows if rw[0] == sheet and rw[1] == sc)
        ws.cell(sr + 2 + i, 2 + j, abs(row[8]) if row[8] is not None else None).number_format = PCT
bc = BarChart()
bc.type = "bar"
bc.title = f"Largest |% change in {SHORT}| by parameter (tested range)"
bc.y_axis.title = f"|% change in {SHORT}| vs base"
bc.y_axis.number_format = '0%'
bc.x_axis.delete = False
bc.y_axis.delete = False
bc.legend.position = "b"
bc.gapWidth = 60
bc.overlap = -8
bc.add_data(Reference(ws, min_col=2, max_col=4, min_row=sr + 1, max_row=sr + 1 + len(CASES)), titles_from_data=True)
bc.set_categories(Reference(ws, min_col=1, min_row=sr + 2, max_row=sr + 1 + len(CASES)))
for s, sc in zip(bc.series, SCENARIOS):
    s.graphicalProperties.solidFill = SERIES_COLOR[sc]
    s.graphicalProperties.line.solidFill = "FFFFFF"
bc.height, bc.width = 11, 20
ws.add_chart(bc, f"F{sr}")

# ---------------- Run details ----------------
dws = wb.create_sheet("Run Details (yearly)")
yearly_cols = ["year", "new_PV_kW", "total_PV_kW", "sites_opened", "batt_bought", "batt_in_service",
               "batt_energy_kWh", "demand_MWh", "grid_MWh", "solar_used_MWh", "batt_discharge_MWh",
               "grid_peak_kW", "grid_cost_$"]
header(dws, 1, ["Parameter", "Level", "Value", "PV scenario", f"{SHORT} ({UNIT})", "Cost Z ($)"] + yearly_cols)
for i, row in enumerate(detail_rows):
    for j, v in enumerate(row):
        c = dws.cell(2 + i, 1 + j, round(v, 3) if isinstance(v, float) and j != 4 else v)
        if j in (5, 18) or (j == 4 and UNIT == "$"):
            c.number_format = MONEY
dws.freeze_panes = "G2"
dws.auto_filter.ref = f"A1:{get_column_letter(6 + len(yearly_cols))}{1 + len(detail_rows)}"
for c in range(1, 20):
    dws.column_dimensions[get_column_letter(c)].width = 14

# ---------------- Notes ----------------
nws = wb.create_sheet("Method")
obj_line = {
    "cost": "Objective = cost: minimise total NPV cost Z (grid energy + PV/battery capex + site costs + O&M - salvage).",
    "grid": "Objective = grid: minimise total grid energy imported over the 25-year horizon (kWh, undiscounted). "
            "Costs are NOT in this objective, so cost-only parameters are expected to leave it (almost) unchanged.",
    "peak": f"Objective = peak: minimise grid energy imported in the {WINDOW} window (PEAK_MONTHS/PEAK_HOURS in "
            "microgrid_model.py), summed over 25 years. Uses the sequential month-by-month rep days "
            "(rep_periods_sequential.csv). Costs are NOT in this objective.",
}[OBJECTIVE]
notes = [
    "Method",
    "Model: microgrid_model.py (Gurobi MILP, 12 representative days, 25-year horizon).",
    obj_line,
    "Parameters: prepare_data.PARAMS. For each run a fresh copy of the BASE parameters is taken, ONE parameter is "
    "changed, derived arrays (cost/salvage by year) are recomputed with prepare_data.derive_params, then the model is solved.",
    "Every parameter is therefore reset to its base value before the next parameter is varied.",
    "PV scenarios: PV_SCENARIO = cf_y1, cf_y2, cf_y3 (capacity-factor years 1-3); each run's change is vs that scenario's own base.",
    "Solver settings unchanged from the model: TimeLimit = 600 s, MIPGap = 0.5%. Achieved gap is reported per run; "
    "changes smaller than the gap may partly reflect solver tolerance rather than the parameter.",
    "Infeasible = Gurobi proved no plan meets demand under the grid limit with the max 78 battery modules.",
    *([] if OBJECTIVE == "cost" else [
        "'Cost Z of this plan' = the NPV cost of the energy-minimising plan. Many plans can tie on the energy "
        "objective, so this cost is for information only (the solver does not minimise it)."]),
    f"Scripts: run_sensitivity.py {OBJECTIVE} (solves) and build_workbook.py {OBJECTIVE} (this file).",
]
for i, t in enumerate(notes):
    nws.cell(1 + i, 1, t).font = Font(bold=(i == 0), size=14 if i == 0 else 11)
nws.column_dimensions["A"].width = 150

wb.save(OUT)
print(f"saved {OUT}")
