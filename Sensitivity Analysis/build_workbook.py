"""
build_workbook.py -- STEP 2 of 2: turn raw_results[_<objective>].json into the sensitivity Excel workbook.
(STEP 1 is run_sensitivity.py, which solves the model. This script does NOT solve anything.)

HOW TO RUN (from the project root; needs openpyxl, plus the packages of run_sensitivity.py because it is imported)
  python "Sensitivity Analysis/build_workbook.py" [cost|grid|peak] [output.xlsx]
  Default: cost objective, saved in this folder under the name set in CFG below.

WARNING: an existing workbook with the same name is OVERWRITTEN, including manual edits made in Excel. Give a
different output name to keep them. Close the file in Excel first, or saving fails with "Permission denied".

EXPECTED OUTPUT: one .xlsx file, and the console line "saved <path>". Sheets, in order:
  Summary               smallest/largest change per parameter and PV scenario + bar chart comparing parameters
  7 parameter sheets    one row per level: objective, change vs base ($ or GWh, and %), batteries, PV, MIP gap,
                        plus a line chart with one line per PV scenario
  Run Details (yearly)  one row per year of each feasible run (PV, batteries, grid, solar, ...)
  Method                notes on how the runs were done
Infeasible runs show "Infeasible" / "n/a" and are left out of the charts and the Summary comparison.
"""
# standard library
import json
import sys
from pathlib import Path

# openpyxl writes the Excel file (cells, charts, formatting)
from openpyxl import Workbook
from openpyxl.chart import BarChart, Reference, ScatterChart, Series
from openpyxl.chart.marker import Marker
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

sys.path.insert(0, str(Path(__file__).resolve().parent))
# reuse the test levels, scenario names and file paths from step 1 (importing it starts no solves)
from run_sensitivity import CASES, OBJECTIVES, SCENARIOS, mm, raw_path  # noqa: E402

HERE = Path(__file__).resolve().parent
# 1st command-line argument: which objective's results to use
OBJECTIVE = sys.argv[1] if len(sys.argv) > 1 else "cost"
assert OBJECTIVE in OBJECTIVES, f"objective must be one of {OBJECTIVES}"

# text describing the peak window, taken from microgrid_model.py (used in the peak workbook)
h0, h1 = mm.PEAK_HOURS[0], mm.PEAK_HOURS[-1] + 1
months = "-".join(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"][m - 1]
                  for m in (mm.PEAK_MONTHS[0], mm.PEAK_MONTHS[-1]))
WINDOW = f"{months}, {h0}:00-{h1}:00"

# Settings for each objective: which result to report, its name and unit, number formats, output file name.
# Energy is stored in kWh and shown in GWh (scale 1e-6); cost is shown in $ (charts in $M).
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
# 2nd command-line argument: output file (optional)
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / CFG["out"]
SHORT, UNIT, FMT = CFG["short"], CFG["unit"], CFG["fmt"]

# formatting: chart colours and markers per PV scenario, then cell styles and number formats
SERIES_COLOR = {"cf_y1": "257DE0", "cf_y2": "F47230", "cf_y3": "00B894"}   # fixed categorical order
SERIES_MARKER = {"cf_y1": "circle", "cf_y2": "square", "cf_y3": "triangle"}
HDR = PatternFill("solid", fgColor="1F3864")
BASEFILL = PatternFill("solid", fgColor="FFF2CC")
HFONT = Font(bold=True, color="FFFFFF")
THIN = Border(bottom=Side(style="thin", color="BFBFBF"))
MONEY = '"$"#,##0'
PCT = '0.000%'

# load all saved runs: {run name: result dictionary}
res = json.loads(raw_path(OBJECTIVE).read_text())


def run(key, lab, sc):
    #Inputs: key - parameter name, lab - level label, sc - PV scenario
    #Output: its result dictionary, or None if it has not been run. "Base Case" returns the shared base run.
    
    return res.get(f"BASE|{sc}" if lab == "Base Case" else f"{key}|{lab}|{sc}")


def metric(x):
    #Return the objective value of a feasible run x in the unit shown in Excel.

    #Output: whole $ for cost; GWh rounded to 6 decimals for grid/peak.

    # value in Excel = saved value x scale  (cost: $ x 1; grid/peak: kWh x 1e-6 = GWh)
    v = x[CFG["key"]] * CFG["scale"]
    return round(v) if UNIT == "$" else round(v, 6)


def header(ws, row, labels, col=1):
    #Formatting only: write a list of labels as a formatted header row on sheet ws, starting at column col.
    for j, t in enumerate(labels):
        c = ws.cell(row, col + j, t)
        c.fill, c.font = HDR, HFONT
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)


def fmt_val(key, v):
    #Return a parameter value as text: rates as a percentage (0.02 -> "2.0%"), others as a number (22000 -> "22,000").
    return f"{v:.1%}" if key in ("demand_growth_g", "pv_cost_annual_change") else f"{v:,g}"


def du(s):   # unit suffix for a delta column
    #Return the unit label for a change column, "($)" or "(GWh)". The argument s is not used.
    return f"({UNIT})"


# ---------------- Start the workbook ----------------
# summary_rows and detail_rows are filled while the parameter sheets are built, then written to their own sheets
wb = Workbook()
summary = wb.active
summary.title = "Summary"
summary_rows = []
detail_rows = []
# grid/peak workbooks also show the cost of each plan
extra = [] if OBJECTIVE == "cost" else [f"Cost Z of this plan {s} ($)" for s in SCENARIOS]

# ---------------- One sheet per parameter ----------------
for sheet, key, unit, levels in CASES:
    # STEP 1: new sheet (Excel allows 31 characters in a sheet name); sort the levels from lowest to highest value
    ws = wb.create_sheet(sheet[:31])
    lv = sorted(levels, key=lambda t: t[1])            # ascending parameter value (x-axis order)
    base_val = next(v for l, v in levels if l == "Base Case")
    # formatting: title and short explanation at the top of the sheet
    ws["A1"] = (f"{sheet}  ({key}, {unit})  -  base case = {fmt_val(key, base_val)}   |   "
                f"objective: {CFG['name']} ({UNIT})")
    ws["A1"].font = Font(bold=True, size=14)
    ws["A2"] = (f"One-at-a-time: only this parameter changes; all others at base. Change in {SHORT} is measured "
                "against the base case of the SAME PV scenario. Yellow = base case.")
    ws["A2"].font = Font(italic=True, color="666666")

    # STEP 2: column headings; after the first two, each group has 3 columns, one per PV scenario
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
    # data starts in row 5 (r0); base_row = row of the base case, used by the change formulas
    base_row = r0 + [l for l, _ in lv].index("Base Case")
    # STEP 3: one row per level (label, value, then results for each PV scenario)
    for i, (lab, val) in enumerate(lv):
        r = r0 + i
        ws.cell(r, 1, lab)
        ws.cell(r, 2, val).number_format = '0.0%' if key in ("demand_growth_g", "pv_cost_annual_change") else '#,##0.##'
        for j, sc in enumerate(SCENARIOS):
            # x = saved result of this level and scenario ({} if not run)
            x = run(key, lab, sc) or {}
            # objective value, or "Infeasible" / "not run"
            zc = ws.cell(r, 3 + j)
            if x.get("feasible"):
                zc.value, zc.number_format = metric(x), FMT
            else:
                zc.value = "Infeasible" if x else "not run"
            zl = get_column_letter(3 + j)
            # change vs base as live Excel formulas (base row fixed with $, so it is the same scenario's base):
            #   change   = value - base                 (columns 6-8)
            #   % change = (value - base) / base        (columns 9-11)
            # "n/a" when the level is infeasible
            ref = f"{zl}{r}", f"{zl}${base_row}"
            ws.cell(r, 6 + j, f'=IF(ISNUMBER({ref[0]}),{ref[0]}-{ref[1]},"n/a")').number_format = FMT
            ws.cell(r, 9 + j, f'=IF(ISNUMBER({ref[0]}),({ref[0]}-{ref[1]})/{ref[1]},"n/a")').number_format = PCT
            if x.get("feasible"):
                # decisions copied from the saved run (no calculation):
                # columns 12-14 batteries bought, 15-17 first battery year, 18-20 total PV, 21-23 MIP gap,
                # 24-26 cost Z of the plan (grid/peak workbooks only)
                ws.cell(r, 12 + j, x["total_batt_bought"])
                ws.cell(r, 15 + j, x["first_batt_year"] or "never")
                ws.cell(r, 18 + j, round(x["total_PV_kW"])).number_format = '#,##0'
                ws.cell(r, 21 + j, x["gap"]).number_format = '0.00%'
                if extra:
                    ws.cell(r, 24 + j, round(x["Z"])).number_format = MONEY
                # keep the yearly results for the Run Details sheet
                for yr in x["yearly"]:
                    detail_rows.append([sheet, lab, val, sc, metric(x), round(x["Z"])] + list(yr.values()))
            else:
                # no plan found, so there are no decisions to show
                for c in (12, 15, 18, 21) + ((24,) if extra else ()):
                    ws.cell(r, c + j, "n/a")
        # formatting: row border, and yellow fill for the base case
        for c in range(1, len(cols) + 1):
            ws.cell(r, c).border = THIN
            if lab == "Base Case":
                ws.cell(r, c).fill = BASEFILL
    last = r0 + len(lv) - 1

    # STEP 4: chart data, placed 2 columns right of the table (column hc):
    #   x = parameter value (=B), y = objective / chart_div (cost: $ / 1e6 = $M; grid/peak: GWh / 1 = GWh)
    #   NA() for infeasible levels so the point is skipped instead of plotted at 0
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

    # STEP 5: line chart of the chart data: x = parameter value, y = objective, one line per PV scenario.
    # formatting only from here to the end of the chart (titles, axes, colours, markers, size, position)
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
    ch.height, ch.width = 9.5, 18   # size in cm
    ws.add_chart(ch, f"A{last + 3}")

    # formatting: column widths, header height, freeze the header rows and first two columns
    for c in range(1, len(cols) + 5):
        ws.column_dimensions[get_column_letter(c)].width = 15
    ws.column_dimensions["A"].width = 16
    ws.row_dimensions[4].height = 45
    ws.freeze_panes = "C5"

    # STEP 6: summary numbers for this parameter, one row per PV scenario
    # (calculated in Python here, written to the Summary sheet later)
    # summary: among NON-base, feasible levels -> smallest and largest |Δ|
    for sc in SCENARIOS:
        # b = base objective of this PV scenario
        b = metric(run(key, "Base Case", sc))
        # pts = (label, value, change, % change as a fraction) for each feasible non-base level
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
        # lowest change = level with the smallest |value - base|; highest change = the largest (sign is kept)
        lo = min(pts, key=lambda t: abs(t[2])) if pts else None
        hi = max(pts, key=lambda t: abs(t[2])) if pts else None
        if hi and abs(hi[3]) < 1e-7:                    # every level gives the same objective -> no winner
            lo = hi = ("no change (all levels)", None, 0, 0)
        # row = parameter, scenario, base, lowest (level, change, % change), highest (level, change, % change),
        #       swing, infeasible levels
        # swing = max %change - min %change, with the base (0%) included, e.g. -2% and +3% -> 5%
        summary_rows.append([sheet, sc, b,
                             lo[0] if lo else "-", lo[2] if lo else None, lo[3] if lo else None,
                             hi[0] if hi else "-", hi[2] if hi else None, hi[3] if hi else None,
                             (max(p[3] for p in pts + [(0, 0, 0, 0)]) - min(p[3] for p in pts + [(0, 0, 0, 0)]))
                             if pts else None,
                             ", ".join(infeasible) or "none"])

# ---------------- Summary sheet ----------------
# writes the summary_rows calculated in STEP 6 (no new calculation); titles/fonts/widths are formatting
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
# one row per parameter and PV scenario (7 x 3 = 21 rows)
for i, row in enumerate(summary_rows):
    r = 5 + i
    for j, v in enumerate(row):
        c = ws.cell(r, 1 + j, v)
        c.border = THIN
        # formatting: objective columns as $ or GWh, % columns as percentages
        if j in (2, 4, 7):
            c.number_format = FMT
        if j in (5, 8, 9):
            c.number_format = PCT
    if row[1] == "cf_y1" and i:   # thick line above each new parameter
        for j in range(len(cols)):
            ws.cell(r, 1 + j).border = Border(top=Side(style="medium", color="1F3864"), bottom=THIN.bottom)
# formatting: column widths, header height, freeze headers
for j, w in enumerate([28, 12, 16, 18, 15, 13, 18, 15, 13, 20, 22]):
    ws.column_dimensions[get_column_letter(1 + j)].width = w
ws.row_dimensions[4].height = 45
ws.freeze_panes = "A5"

# small table under the summary: largest |% change| of each parameter, used by the bar chart
#   value = |highest % change| (row[8]), so a -4% and a +4% change give the same bar length
sr = 5 + len(summary_rows) + 2
ws.cell(sr, 1, "Largest |%Δ| per parameter (chart data)").font = Font(bold=True)
header(ws, sr + 1, ["Parameter"] + SCENARIOS)
for i, (sheet, *_rest) in enumerate(CASES):
    ws.cell(sr + 2 + i, 1, sheet)
    for j, sc in enumerate(SCENARIOS):
        row = next(rw for rw in summary_rows if rw[0] == sheet and rw[1] == sc)
        ws.cell(sr + 2 + i, 2 + j, abs(row[8]) if row[8] is not None else None).number_format = PCT
# bar chart: longer bar = the objective changed more over the levels that were tested
# formatting only from here to the end of the chart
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
# one row per run and year; column names must match the yearly rows of run_sensitivity.py (same order)
dws = wb.create_sheet("Run Details (yearly)")
yearly_cols = ["year", "new_PV_kW", "total_PV_kW", "sites_opened", "batt_bought", "batt_in_service",
               "batt_energy_kWh", "demand_MWh", "grid_MWh", "solar_used_MWh", "batt_discharge_MWh",
               "grid_peak_kW", "grid_cost_$"]
header(dws, 1, ["Parameter", "Level", "Value", "PV scenario", f"{SHORT} ({UNIT})", "Cost Z ($)"] + yearly_cols)
# values copied from the saved runs; decimals rounded to 3 places (except the objective column, j = 4)
for i, row in enumerate(detail_rows):
    for j, v in enumerate(row):
        c = dws.cell(2 + i, 1 + j, round(v, 3) if isinstance(v, float) and j != 4 else v)
        if j in (5, 18) or (j == 4 and UNIT == "$"):
            c.number_format = MONEY
# formatting: freeze headers, add filter buttons, column widths
dws.freeze_panes = "G2"
dws.auto_filter.ref = f"A1:{get_column_letter(6 + len(yearly_cols))}{1 + len(detail_rows)}"
for c in range(1, 20):
    dws.column_dimensions[get_column_letter(c)].width = 14

# ---------------- Notes ----------------
nws = wb.create_sheet("Method")
# explanation of the objective used, then the rest of the method notes (one cell per line)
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
# formatting: one note per row, first row as a bold title
for i, t in enumerate(notes):
    nws.cell(1 + i, 1, t).font = Font(bold=(i == 0), size=14 if i == 0 else 11)
nws.column_dimensions["A"].width = 150

# save the workbook; expected console output: "saved <path>"
wb.save(OUT)
print(f"saved {OUT}")
