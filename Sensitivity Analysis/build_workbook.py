"""
build_workbook.py -- turn raw_results.json (from run_sensitivity.py) into the sensitivity Excel workbook.
Usage:  python "Sensitivity Analysis/build_workbook.py" [output.xlsx]
"""
import json
import sys
from pathlib import Path

from openpyxl import Workbook
from openpyxl.chart import BarChart, Reference, ScatterChart, Series
from openpyxl.chart.layout import Layout, ManualLayout
from openpyxl.chart.marker import Marker
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_sensitivity import CASES, RAW, SCENARIOS  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "Sensitivity Analysis - All PV Scenarios.xlsx"

SERIES_COLOR = {"cf_y1": "257DE0", "cf_y2": "F47230", "cf_y3": "00B894"}   # fixed categorical order
SERIES_MARKER = {"cf_y1": "circle", "cf_y2": "square", "cf_y3": "triangle"}
HDR = PatternFill("solid", fgColor="1F3864")
BASEFILL = PatternFill("solid", fgColor="FFF2CC")
INFFILL = PatternFill("solid", fgColor="F2F2F2")
HFONT = Font(bold=True, color="FFFFFF")
THIN = Border(bottom=Side(style="thin", color="BFBFBF"))
MONEY = '"$"#,##0'
PCT = '0.000%'

res = json.loads(RAW.read_text())


def run(key, lab, sc):
    return res.get(f"BASE|{sc}" if lab == "Base Case" else f"{key}|{lab}|{sc}")


def header(ws, row, labels, col=1):
    for j, t in enumerate(labels):
        c = ws.cell(row, col + j, t)
        c.fill, c.font = HDR, HFONT
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)


def fmt_val(key, v):
    return f"{v:.1%}" if key in ("demand_growth_g", "pv_cost_annual_change") else f"{v:,g}"


wb = Workbook()
summary = wb.active
summary.title = "Summary"
summary_rows = []        # filled per parameter sheet
detail_rows = []

for sheet, key, unit, levels in CASES:
    ws = wb.create_sheet(sheet[:31])
    lv = sorted(levels, key=lambda t: t[1])            # ascending parameter value (x-axis order)
    base_val = next(v for l, v in levels if l == "Base Case")
    ws["A1"] = f"{sheet}  ({key}, {unit})  -  base case = {fmt_val(key, base_val)}"
    ws["A1"].font = Font(bold=True, size=14)
    ws["A2"] = ("One-at-a-time: only this parameter changes; all others at base. "
                "Change in Z is measured against the base case of the SAME PV scenario. Yellow = base case.")
    ws["A2"].font = Font(italic=True, color="666666")

    cols = (["Level of change", f"Value ({unit})"]
            + [f"Z {s}" for s in SCENARIOS]
            + [f"ΔZ {s} ($)" for s in SCENARIOS]
            + [f"ΔZ {s} (%)" for s in SCENARIOS]
            + [f"Batteries bought {s}" for s in SCENARIOS]
            + [f"First battery year {s}" for s in SCENARIOS]
            + [f"Total PV kW {s}" for s in SCENARIOS]
            + [f"MIP gap {s}" for s in SCENARIOS])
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
                zc.value, zc.number_format = round(x["Z"]), MONEY
            else:
                zc.value = "Infeasible" if x else "not run"
            zl = get_column_letter(3 + j)
            ref = f"{zl}{r}", f"{zl}${base_row}"
            d = ws.cell(r, 6 + j, f'=IF(ISNUMBER({ref[0]}),{ref[0]}-{ref[1]},"n/a")')
            d.number_format = MONEY
            p = ws.cell(r, 9 + j, f'=IF(ISNUMBER({ref[0]}),({ref[0]}-{ref[1]})/{ref[1]},"n/a")')
            p.number_format = PCT
            if x.get("feasible"):
                ws.cell(r, 12 + j, x["total_batt_bought"])
                ws.cell(r, 15 + j, x["first_batt_year"] or "never")
                ws.cell(r, 18 + j, round(x["total_PV_kW"])).number_format = '#,##0'
                ws.cell(r, 21 + j, x["gap"]).number_format = '0.00%'
                for yr in x["yearly"]:
                    detail_rows.append([sheet, lab, val, sc, x["Z"]] + list(yr.values()))
            else:
                for c in (12, 15, 18, 21):
                    ws.cell(r, c + j, "n/a")
        for c in range(1, len(cols) + 1):
            ws.cell(r, c).border = THIN
            if lab == "Base Case":
                ws.cell(r, c).fill = BASEFILL
    last = r0 + len(lv) - 1

    # chart data helper ($M, #N/A for infeasible so the point is skipped, not plotted at 0)
    hc = len(cols) + 2
    ws.cell(4, hc, "Chart data").font = Font(bold=True, color="666666")
    for j, sc in enumerate(SCENARIOS):
        ws.cell(4, hc + 1 + j, f"Z {sc} ($M)").font = Font(color="666666")
    for i in range(len(lv)):
        r = r0 + i
        ws.cell(r, hc, f"=B{r}")
        for j in range(3):
            zl = get_column_letter(3 + j)
            ws.cell(r, hc + 1 + j, f"=IF(ISNUMBER({zl}{r}),{zl}{r}/1000000,NA())").number_format = '0.000'

    ch = ScatterChart()
    ch.title = f"Total NPV cost Z vs {sheet}"
    ch.style = 13
    ch.x_axis.title = f"{sheet} ({unit})"
    ch.y_axis.title = "Objective Z ($M, NPV)"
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
    ws.row_dimensions[4].height = 32
    ws.freeze_panes = "C5"

    # summary: among NON-base, feasible levels -> smallest and largest |ΔZ|
    for sc in SCENARIOS:
        b = run(key, "Base Case", sc)
        pts = []
        infeasible = []
        for lab, val in levels:
            if lab == "Base Case":
                continue
            x = run(key, lab, sc)
            if x and x.get("feasible"):
                pts.append((lab, val, x["Z"] - b["Z"], (x["Z"] - b["Z"]) / b["Z"]))
            else:
                infeasible.append(lab)
        lo = min(pts, key=lambda t: abs(t[2])) if pts else None
        hi = max(pts, key=lambda t: abs(t[2])) if pts else None
        summary_rows.append([sheet, sc, round(b["Z"]),
                             lo[0] if lo else "-", round(lo[2]) if lo else None, lo[3] if lo else None,
                             hi[0] if hi else "-", round(hi[2]) if hi else None, hi[3] if hi else None,
                             (max(p[3] for p in pts) - min(min(p[3] for p in pts), 0)) if pts else None,
                             ", ".join(infeasible) or "none"])

# ---------------- Summary sheet ----------------
ws = summary
ws["A1"] = "Sensitivity Analysis Summary - Objective Z (total NPV cost) for PV scenarios cf_y1, cf_y2, cf_y3"
ws["A1"].font = Font(bold=True, size=14)
ws["A2"] = ("Lowest / highest change = the non-base level with the smallest / largest |ΔZ| vs the base case of the same "
            "PV scenario (infeasible levels excluded). Sign shows direction (+ = Z goes up).")
ws["A2"].font = Font(italic=True, color="666666")
cols = ["Parameter", "PV scenario", "Base Z ($)", "Lowest-change level", "Lowest ΔZ ($)", "Lowest ΔZ (%)",
        "Highest-change level", "Highest ΔZ ($)", "Highest ΔZ (%)", "Swing: max %ΔZ − min %ΔZ (incl. base 0)",
        "Infeasible levels"]
header(ws, 4, cols)
for i, row in enumerate(summary_rows):
    r = 5 + i
    for j, v in enumerate(row):
        c = ws.cell(r, 1 + j, v)
        c.border = THIN
        if j in (2, 4, 7):
            c.number_format = MONEY
        if j in (5, 8, 9):
            c.number_format = PCT
    if row[1] == "cf_y1" and i:
        for j in range(len(cols)):
            ws.cell(r, 1 + j).border = Border(top=Side(style="medium", color="1F3864"), bottom=THIN.bottom)
widths = [28, 12, 16, 18, 15, 13, 18, 15, 13, 20, 22]
for j, w in enumerate(widths):
    ws.column_dimensions[get_column_letter(1 + j)].width = w
ws.row_dimensions[4].height = 45
ws.freeze_panes = "A5"

# swing chart: largest |%ΔZ| per parameter, clustered by PV scenario
sr = 5 + len(summary_rows) + 2
ws.cell(sr, 1, "Largest |%ΔZ| per parameter (chart data)").font = Font(bold=True)
header(ws, sr + 1, ["Parameter"] + SCENARIOS)
for i, (sheet, *_rest) in enumerate(CASES):
    ws.cell(sr + 2 + i, 1, sheet)
    for j, sc in enumerate(SCENARIOS):
        row = next(rw for rw in summary_rows if rw[0] == sheet and rw[1] == sc)
        ws.cell(sr + 2 + i, 2 + j, abs(row[8]) if row[8] is not None else None).number_format = PCT
bc = BarChart()
bc.type = "bar"
bc.title = "Largest |% change in Z| by parameter (tested range)"
bc.y_axis.title = "|% change in Z| vs base"
bc.y_axis.number_format = '0%'
bc.x_axis.delete = False
bc.y_axis.delete = False
bc.legend.position = "b"
bc.gapWidth = 60
bc.overlap = -8
data = Reference(ws, min_col=2, max_col=4, min_row=sr + 1, max_row=sr + 1 + len(CASES))
cats = Reference(ws, min_col=1, min_row=sr + 2, max_row=sr + 1 + len(CASES))
bc.add_data(data, titles_from_data=True)
bc.set_categories(cats)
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
header(dws, 1, ["Parameter", "Level", "Value", "PV scenario", "Z ($)"] + yearly_cols)
for i, row in enumerate(detail_rows):
    for j, v in enumerate(row):
        c = dws.cell(2 + i, 1 + j, round(v, 3) if isinstance(v, float) else v)
        if j in (4, 17):
            c.number_format = MONEY
dws.freeze_panes = "F2"
dws.auto_filter.ref = f"A1:{get_column_letter(5 + len(yearly_cols))}{1 + len(detail_rows)}"
for c in range(1, 19):
    dws.column_dimensions[get_column_letter(c)].width = 14

# ---------------- Notes ----------------
nws = wb.create_sheet("Method")
notes = [
    "Method",
    "Model: microgrid_model.py (Gurobi MILP, 12 representative days, 25-year horizon), objective = cost (Z).",
    "Parameters: prepare_data.PARAMS. For each run a fresh copy of the BASE parameters is taken, ONE parameter is "
    "changed, derived arrays (cost/salvage by year) are recomputed with prepare_data.derive_params, then the model is solved.",
    "Every parameter is therefore reset to its base value before the next parameter is varied.",
    "PV scenarios: PV_SCENARIO = cf_y1, cf_y2, cf_y3 (capacity-factor years 1-3); each run's ΔZ is vs that scenario's own base.",
    f"Solver settings unchanged from the model: TimeLimit = 600 s, MIPGap = 0.5%. Achieved gap is reported per run; "
    "ΔZ smaller than the gap x Z may partly reflect solver tolerance rather than the parameter.",
    "Infeasible = Gurobi proved no plan meets demand under the grid limit with the max 78 battery modules.",
    "Scripts: Sensitivity Analysis/run_sensitivity.py (solves) and build_workbook.py (this file).",
]
for i, t in enumerate(notes):
    nws.cell(1 + i, 1, t).font = Font(bold=(i == 0), size=14 if i == 0 else 11)
nws.column_dimensions["A"].width = 150

wb.save(OUT)
print(f"saved {OUT}")
