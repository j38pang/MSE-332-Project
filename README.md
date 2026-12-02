# MSE-332-Project

## Requirements
- Python packages: `pandas`, `numpy`, `scikit-learn`, `gurobipy`, `openpyxl`
- Input data in `Data/`:
  - `DemandProfile_UW.csv`: 15-minute campus demand
  - `SolarPVData.csv`: hourly PV capacity factors

## Steps to Run

All settings live in the CONFIG block at the top of each script. Edit them there and rerun the script.

### 1. `prepare_data.py`: prepare data and parameters
```
python prepare_data.py
```
**Reads:** `Data/DemandProfile_UW.csv`, `Data/SolarPVData.csv`

**Outputs (`processed/`):**
| File | Description |
|---|---|
| `model_hourly.csv` | 8,760 hourly rows (Jan 1 to Dec 31): demand, PV capacity factors (`cf_y1`, `cf_y2`, `cf_y3`), time-of-use bucket and price |
| `rep_periods.csv` | 12 representative days from k-means clustering (24 h each), with weights that add up to 365 |
| `rep_periods_sequential.csv` | 12 representative days, one per calendar month (used only when `OBJECTIVE = "peak"`) |
| `day_map.csv` | Which representative day each of the 365 real days maps to |
| `parameters.json` | model parameters, stored as value, unit and note |

### 2. `microgrid_model.py`: optimization model
```
python microgrid_model.py
```
**Settings:** `PV_SCENARIO` (`cf_y1` / `cf_y2` / `cf_y3`), `OBJECTIVE` (`"cost"` / `"grid"` / `"peak"`), `PEAK_MONTHS`, `PEAK_HOURS`, `TIME_LIMIT_S`, `MIP_GAP`

**Reads:** `processed/parameters.json`, `processed/rep_periods.csv` (or `rep_periods_sequential.csv` when `OBJECTIVE = "peak"`)

**Outputs (`results/`):**
| File | Description |
|---|---|
| `yearly_results.csv` | One row per year of the 25-year horizon |
| `pv_sites.csv` | Each site's opening year, PV kW built and capacity |
| `dispatch_first_last_year.csv` | Hourly dispatch on the representative days for year 1 and the final year (grid, solar, charge, discharge, state of charge) |
| `soc_all_years.csv` | Battery state of charge for every hour of every year (written only when `OBJECTIVE` is not `"peak"`) |
| `infeasible.ilp` | Written only if the model is infeasible |

Every run overwrites the files in `results/`.

### 3. `prepare_outages.py`: generate random grid outages
```
python prepare_outages.py
```
**Settings:** `OUTAGE_FRACTION`, `OUTAGE_BASIS`, `N_RUNS`, seed, outage count and duration ranges

**Reads:** `processed/model_hourly.csv`, `processed/parameters.json`

**Outputs (`processed/`):**
| File | Description |
|---|---|
| `outage_events.csv` | One row per outage: run, event, year, start hour, month, day, duration |
| `outage_params.json` | Outage settings used by `stress_test.py` |

### 4. `stress_test.py`: resilience stress test
Run `microgrid_model.py` with `OBJECTIVE = "cost"` first, so `soc_all_years.csv` is up to date.
```
python stress_test.py
```
**Settings:** `PV_SCENARIO` (must match step 2), `DESIGN` (`"base_model"` / `"grid_only"`), `SOC_SOURCE`

**Reads:** `processed/parameters.json`, `model_hourly.csv`, `outage_events.csv`, `outage_params.json`, `day_map.csv`, `results/yearly_results.csv`, `results/soc_all_years.csv`

**Outputs (`results/`, `<tag>` = design + outage %, e.g. `base_model_f50`):**
| File | Description |
|---|---|
| `stress_events_<tag>.csv` | One row per outage |
| `stress_runs_<tag>.csv` | One row per 25-year run |
| `stress_summary.csv` | One row per tag; each run adds or replaces its own row |


## AI Use Statement
Generative AI (Claude) was used to help generate code to prepare data and run the Gurobi Optimization model. All code was reviewed by the group to confirm consistency and alignment with the model in our report. 
