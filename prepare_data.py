"""
prepare_data.py -- load, align and reduce the UW demand + PV data, and write the model parameters.

Reads (Data/):
    DemandProfile_UW.csv   15-min campus demand (columns DATE, TIME, kW, ..)
    SolarPVData.csv        hourly PV capacity factors (columns Month, Day, Hour, Year 1/2/3 capacity factor %)

Writes (processed/):
    model_hourly.csv   8760 rows, Jan 1 -> Dec 31: demand_kw, cf_y1, cf_y2, cf_y3, tou_bucket, price_per_kwh
    rep_periods.csv    K representative days x 24 h: same columns + p, h, weight (days represented; sum = 365)
    rep_periods_sequential.csv  one representative day per calendar month (used by the peak objective)
    day_map.csv        365 rows: which k-means representative day p each real day (Jan 1 -> Dec 31) belongs to
    parameters.json    every model parameter as {value, unit, source} for the Gurobi script
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

# =============================================================================
# CONFIG
# =============================================================================
ROOT = Path(__file__).resolve().parent
DEMAND_CSV = ROOT / "Data" / "DemandProfile_UW.csv"
PV_CSV = ROOT / "Data" / "SolarPVData.csv"
OUT_DIR = ROOT / "processed"

K_REP_DAYS = 12        # representative days for the k-means version
K_SEQ_DAYS = 12        # periods for the sequential version (12 = one per calendar month)
SEQ_ADD_PEAK_DAY = False   # True -> extra 1-day period for the peak-demand day (K_SEQ_DAYS + 1 periods)

# OEB TOU prices ($/kWh) Nov 1 2026 - Oct 31 2027: off-peak, mid-peak, on-peak.
TOU_PRICE = [0.091, 0.146, 0.189]

SCEN = ["cf_y1", "cf_y2", "cf_y3"] # the three PV scenarios
SITES = ["F", "C", "H", "L", "O", "X", "V", "S", "K", "M", "W"] # ground field + 9 parking lots
HORIZON = 25  # planning years


# =============================================================================
# PARAMETERS
# =============================================================================
def P(value, unit, source="PLACEHOLDER"):
    """Store one parameter with its unit and where the number came from, e.g. P(0.04, "1/yr", "common estimate")
    -> {"value": 0.04, "unit": "1/yr", "source": "common estimate"}. Other code reads the number with ["value"]."""
    return {"value": value, "unit": unit, "source": source}


PARAMS = {
    # general
    "horizon_years":              P(HORIZON, "years", "model decision"), #25 years
    "discount_rate_r":            P(0.04, "1/yr", "common estimate"), #0.04
    "demand_growth_g":            P(0.02, "1/yr", "campus plan"), #0.02
    "grid_max_G_max_kW":          P(22000.0, "kW", 'assumed'), #22000

    # PV parameters
    "pv_existing_x0_kW":          P(60, "kW", 'doc'), #60
    "pv_site_capacity_C_a_kW":    P({"F": 10308,
                                      "C": 2485,
                                      "H": 736, 
                                      "L": 635, 
                                      "O": 660, 
                                      "X": 2052, 
                                      "V": 227, 
                                      "S": 228, 
                                      "K": 273, 
                                      "M": 615,
                                      "W": 522}, "kW", "Calculations"),
    "pv_site_fixed_cost_F_a":     P({"F": 4276258,
                                      "C":797827,
                                      "H":327005, 
                                      "L":189957, 
                                      "O":377685, 
                                      "X":715685, 
                                      "V":161302, 
                                      "S":126957, 
                                      "K":170422, 
                                      "M":203678,
                                      "W":212828}, "$", "Calculations"), 
    "pv_cost_year1_per_kW":       P({"F":1250, #1250
                                      "C":2904, #2904
                                      "H":2904, #2904
                                      "L":2904, #2904
                                      "O":2904, #2904
                                      "X":2904, #2904
                                      "V":2904, #2904
                                      "S":2904, #2904
                                      "K":2904, #2904
                                      "M": 2904,#2904
                                      "W": 2904}, "$/kW", "Calculations"), # #2904
    "pv_cost_annual_change":      P(0, "1/yr", "ignored" ), # 0
    "pv_om_per_kW_yr":            P(21, "$/kW/yr", "website"), #21
    "pv_life_years":              P(25, "years", 'researched'), # 25

    # battery module parameters
    "battery_energy_e_kWh":       P(514, "kWh/module", 'researched'), #514
    "battery_power_p_kW":         P(125, "kW/module", 'researched'), #125
    "battery_max_modules_N_max":  P(78, "modules", "based on UCSD"), #78
    "battery_charge_eff_mc":      P(0.95, "-", 'researched'), #0.95
    "battery_discharge_eff_md":   P(0.95, "-", 'researched'), #0.95
    "battery_life_L_years":       P(15, "years", 'researched'),#15
    "battery_fade_per_year":      P(0, "1/yr", 'researched'), #0
    "battery_cost_year1":         P(212000, "$/module", 'tesla battery'), # 212000
    "battery_cost_annual_change": P(0, "1/yr", 'ignored'), #0
    "battery_om_per_module_yr":   P(5300, "$/module/yr", 'researched'), #5300
}


def derive_params(params, df):
    """Year-by-year arrays the Gurobi model needs, built from the entries above plus the data.
    Year-indexed lists: element 0 = year 1. q_s list: element s = share of capacity left at age s.

    Inputs: params - the PARAMS dictionary above (or a changed copy, as in the sensitivity analysis)
            df     - the 8760-hour table from build_hourly() (only used for data_summary)
    Output: dictionary of new parameters, each stored with P(value, unit, source). main() adds them to PARAMS
            and writes everything to processed/parameters.json:
              pv_cost_K_PV_a_y          {site: [25 costs]}  $/kW for PV bought at site a in year y
              battery_cost_K_B_y        [25 costs]          $/module for modules bought in year y
              battery_capacity_share_q_s [L shares]         share of capacity left at age s (0 to 1)
              pv_salvage_sigma_PV_y     [25 fractions]      share of the PV price recovered at the end of year 25
              battery_salvage_sigma_B_y [25 fractions]      same for battery modules
              tou_price_c_b, data_summary                   for reference only (see below)
    """
    v = lambda k: params[k]["value"]              # shortcut: v("discount_rate_r") -> 0.04
    years = range(1, HORIZON + 1)                 # 1, 2, ..., 25
    src = "DERIVED from the parameters"           # "source" label stored with each derived value
    d = {}

    # Note: the exponent is y-1 because the input price is the year-1 price, so year 1 has no change
    # PV cost per kW for site a bought in year y = [year 1 cost for that site]*(1 + annual change)^(y-1)
    d["pv_cost_K_PV_a_y"] = P({a: [v("pv_cost_year1_per_kW")[a] * (1 + v("pv_cost_annual_change")) ** (y - 1)
                                   for y in years] for a in SITES}, "$/kW", src)
    
    # battery cost per module for module bought in year y = [year 1 cost]*(1 + annual change)^(y-1)
    d["battery_cost_K_B_y"] = P([v("battery_cost_year1") * (1 + v("battery_cost_annual_change")) ** (y - 1)
                                 for y in years], "$/module", src)

    # battery capacity share at age s = max(0, 1 - fade * s) for s = 0, 1, ..., L-1. (s = 0 is the year of purchase, so share = 1)
    d["battery_capacity_share_q_s"] = P([max(0.0, 1 - v("battery_fade_per_year") * s)
                                         for s in range(v("battery_life_L_years"))], "-", src)
    # The model uses q_s for the usable storage in year y: E_y = e * sum over modules still in service of q_(age) * n_j.

    # salvage: straight-line remaining-life fraction at the end of the horizon (age = HORIZON - y + 1).
    #   sigma_y = max(0, 1 - age / life), where age = years the equipment has been used by the end of year 25.
    #   Example (battery, life 15): bought in year 25 -> age 1 -> 1 - 1/15 = 14/15 of its price recovered;
    #   bought in year 11 or earlier -> age 15 or more -> 0. PV (life 25): bought in year 1 -> age 25 -> 0.
    #   The model multiplies sigma by the purchase cost and discounts it from the end of year 25.
    d["pv_salvage_sigma_PV_y"] = P([max(0.0, 1 - (HORIZON - y + 1) / v("pv_life_years")) for y in years], "-", src)
    d["battery_salvage_sigma_B_y"] = P([max(0.0, 1 - (HORIZON - y + 1) / v("battery_life_L_years"))
                                        for y in years], "-", src)

    # from the data / OEB (for reference only: the model does not read these two)
    # TOU price per bucket: the 3-price list repeated twice = 6 buckets
    #   (0-2 = winter off/mid/on, 3-5 = summer off/mid/on, same as tou_bucket in add_tou). The prices are the same in
    #   both seasons; only the hours differ. The model takes each hour's price from the price_per_kwh column instead.
    d["tou_price_c_b"] = P(TOU_PRICE * 2, "$/kWh", "OEB RPP")
    # basic facts about the data, to check the inputs look right
    d["data_summary"] = P({
        "n_hours": int(len(df)),
        "demand_annual_kWh": float(df["demand_kw"].sum()),
        "demand_peak_hourly_kW": float(df["demand_kw"].max()),
        "demand_mean_kW": float(df["demand_kw"].mean()),
        "pv_annual_kWh_per_kW": {s: float(df[s].sum()) for s in SCEN},   # sum of hourly CF = yearly kWh per kW of PV
    }, "-", "computed from the data files")
    return d


# =============================================================================
# LOAD + ALIGN
# =============================================================================
def load_demand(path):
    """Read the campus demand file (one value every 15 minutes) and turn it into hourly average demand.

    Input:  path - CSV file with a header row containing Date, Time and kW columns (a title row above it is
                   allowed), then 35,040 rows = 365 days x 96 quarter-hours. Each row is the average demand (kW)
                   over the 15 minutes ENDING at that time, e.g. "00:15" covers 00:00-00:15.
    Output: pandas Series "demand_kw" with 8760 values (one per hour), indexed by the START of the hour,
            e.g. 2025-10-01 00:00 = average demand from 00:00 to 01:00 on Oct 1, 2025.
            (The UW file covers Oct 1, 2025 to Sep 30, 2026.)
            Because each value is an average over one hour, kW in that hour = kWh used in that hour.
    Stops with an error if the header is missing, the row count is not 35,040, a kW value is blank, or the
    times are not exactly 15 minutes apart.
    """
    # 15-min interval-ENDING demand -> hourly mean kW indexed by hour start.
    # STEP 1: read the file as plain text, so a title row above the header and uneven rows do not break it.
    # names=range(12) allows up to 12 columns; "utf-8-sig" removes the hidden BOM character Excel adds.
    raw = pd.read_csv(path, header=None, names=range(12), dtype=str, skip_blank_lines=True, encoding="utf-8-sig")
    raw = raw.dropna(axis=1, how="all")             # remove completely empty columns

    # STEP 2: find the header row, the first row whose first cell is "DATE" (ignoring case and spaces).
    # (If there is none, this line fails with an IndexError.)
    first = raw.iloc[:, 0].fillna("").str.strip().str.upper()
    hdr = first[first == "DATE"].index[0]
    # keep the rows below the header, and use the header as lower-case column names ("date", "time", "kw")
    body = raw.iloc[hdr + 1:].copy()
    body.columns = [str(c).strip().lower() for c in raw.iloc[hdr]]
    body = body.dropna(subset=["date"])             # drop rows with no date (e.g. notes under the data)

    def to_td(s):
        """Convert a time of day such as "13:45" into a length of time since midnight (13 h 45 min).
        The day's last quarter-hour (23:45-24:00) ends at midnight. The UW file writes it as "24:00:00" on the
        same date, which already gives 24 h. If a file writes it as "00:00" instead, it is also turned into 24 h
        so it stays with the date written on that row, not the start of that day."""
        hh, mm = str(s).strip().split(":")[:2]       # "13:45" or "13:45:00" -> hours "13", minutes "45"
        td = pd.Timedelta(hours=int(hh), minutes=int(mm))
        return td if td > pd.Timedelta(0) else pd.Timedelta(hours=24)   # a 00:00 stamp is end-of-day (24:00)

    # STEP 3: full timestamp of the END of each 15-minute interval = date (at midnight) + time of day.
    # format="mixed" lets pandas accept different date formats in the same column.
    end = pd.to_datetime(body["date"], format="mixed").dt.normalize() + body["time"].apply(to_td)
    q = pd.Series(pd.to_numeric(body["kw"]).values, index=pd.DatetimeIndex(end))

    # STEP 4: checks. A full year must have 365 x 96 = 35,040 quarter-hours with no blank kW values,
    # and each timestamp must be exactly 15 minutes after the one before (no gaps, repeats or wrong order).
    assert len(q) == 35040 and q.notna().all(), f"expected 35,040 quarter-hour rows, got {len(q)}"
    assert (q.index.to_series().diff().dropna() == pd.Timedelta(minutes=15)).all(), \
        "demand timestamps are not a clean 15-minute sequence (check the date format / midnight rows)"

    # STEP 5: quarter-hours -> hours.
    # Move each timestamp back 15 min to the START of its interval (00:15 -> 00:00, ..., 01:00 -> 00:45),
    # so the four quarter-hours of an hour all start in that hour, then average them:
    #     demand(hour h) = [ q(h:00-h:15) + q(h:15-h:30) + q(h:30-h:45) + q(h:45-h+1:00) ] / 4
    hourly = q.set_axis(q.index - pd.Timedelta(minutes=15)).resample("h").mean()   # stamps -> interval start
    assert len(hourly) == 8760                      # 365 days x 24 hours
    # name the values "demand_kw" and the index "timestamp" (build_hourly uses these names)
    return hourly.rename("demand_kw").rename_axis("timestamp")


def load_pv(path):
    """Read the hourly PV capacity factors for the three solar years.

    Input:  path - CSV file with a header row starting with "Month", then 8760 rows (one per hour of the year):
                   Month, Day, Hour (1-24), and the capacity factor (%) for cf_y1, cf_y2, cf_y3.
    Output: DataFrame with 8760 rows and columns month, day, hour (0-23), cf_y1, cf_y2, cf_y3.
            Capacity factor = fraction of the panel's rated power produced in that hour (0 to 1),
            so solar available (kW) = CF x installed PV (kW).
    Raises ValueError if the file has no "Month" header, does not have 8760 rows, or has hours outside 1-24.
    """
    # STEP 1: read the file as plain text (dtype=str) so nothing is converted by mistake.
    # names=range(12) allows up to 12 columns; "utf-8-sig" removes the hidden BOM character Excel adds.
    raw = pd.read_csv(path, header=None, names=range(12), dtype=str, encoding="utf-8-sig")
    # remove completely empty rows and columns (e.g. ",,,,," lines left by Excel)
    raw = raw.dropna(axis=0, how="all").dropna(axis=1, how="all").reset_index(drop=True)

    # STEP 2: find the header row, the first row whose first cell is "Month" (ignoring case and spaces).
    # Anything above it, such as a title row, is skipped.
    first = raw.iloc[:, 0].fillna("").str.strip().str.lower()
    if not (first == "month").any():
        raise ValueError(f"{path.name}: no header row starting with 'Month' found. First rows are:\n{raw.head()}")
    hdr = first[first == "month"].index[0]

    # STEP 3: keep the rows below the header and the first 6 columns, and name them.
    pv = raw.iloc[hdr + 1:, :6].copy()
    pv.columns = ["month", "day", "hour_label"] + SCEN
    # convert text to numbers: "23.5%" -> 23.5; anything that is not a number becomes blank (NaN)
    pv = pv.apply(lambda c: pd.to_numeric(c.astype(str).str.replace("%", ""), errors="coerce"))
    # drop rows with no date/hour (e.g. notes or totals under the data)
    pv = pv.dropna(subset=["month", "day", "hour_label"]).reset_index(drop=True)

    # STEP 4: check the file: one full year = 365 days x 24 hours = 8760 rows, with hours numbered 1-24
    if len(pv) != 8760 or not pv["hour_label"].between(1, 24).all():
        raise ValueError(
            f"{path.name} should be the PV file: Month, Day, Hour, then three capacity-factor (%) columns, "
            f"8760 rows.\nFound {len(pv)} data rows; header = {list(raw.iloc[hdr])}\n{pv.head()}")

    # STEP 5: percent -> fraction, CF = value / 100 (e.g. 23.5% -> 0.235).
    # Values above 100% are capped at 1.0, since a panel cannot produce more than its rated power.
    cf = (pv[SCEN] / 100).clip(upper=1.0)           # % -> fraction, cap at 100%

    # STEP 6: fill missing hours. A blank value in one year is replaced by the average of the
    # other two years for the same hour:
    #     CF_y1(t) missing  ->  CF_y1(t) = ( CF_y2(t) + CF_y3(t) ) / 2
    # If only one other year has a value, that value is used. If all three are blank, it stays blank.
    for c in SCEN:
        pv[c] = cf[c].fillna(cf.drop(columns=c).mean(axis=1))

    # STEP 7: convert hour labels to the model's hour index.
    # The file uses "hour-ending" labels: hour 1 = 00:00-01:00, ..., hour 24 = 23:00-24:00.
    # The model uses the hour start, 0-23, so hour = label - 1.
    pv["hour"] = pv["hour_label"] - 1               # labels 1-24 (hour-ending) -> hour start 0-23
    return pv[["month", "day", "hour"] + SCEN]


def add_tou(df):
    """TOU bucket 0-5 and price per hour (OEB schedule, local clock time). Weekends treated as weekdays.

    Input:  df - hourly table with a "timestamp" column (start of each hour, local time)
    Output: the same table with two new columns:
              tou_bucket     0-5 = season and price period: 0/1/2 = winter off/mid/on, 3/4/5 = summer off/mid/on
              price_per_kwh  grid price for that hour ($/kWh) from TOU_PRICE: off 0.091, mid 0.146, on 0.189
    The model uses price_per_kwh as the grid price c in the cost objective.

    Schedule (OEB time-of-use, by hour start):
                         Off-peak         Mid-peak           On-peak
      Winter (Nov-Apr)   19:00-07:00      11:00-17:00        07:00-11:00, 17:00-19:00
      Summer (May-Oct)   19:00-07:00      07:00-11:00,       11:00-17:00
                                          17:00-19:00
    Simplifications: weekends and holidays get weekday prices (OEB charges off-peak all day), so grid
    energy on those days is slightly over-priced in the model.
    """
    local = pd.DatetimeIndex(df["timestamp"])
    # summer = True for May to October, False for November to April
    summer = np.asarray((local.month >= 5) & (local.month <= 10))
    h = np.asarray(local.hour)                      # hour start, 0-23 (e.g. 7 = 07:00-08:00)
    # the three daytime blocks; every hour outside them (19:00-07:00) is off-peak
    morning, midday, evening = (h >= 7) & (h < 11), (h >= 11) & (h < 17), (h >= 17) & (h < 19)
    # np.where(condition, A, B) picks A where the condition is True and B where it is False, hour by hour
    on = np.where(summer, midday, morning | evening)        # winter on: 7-11, 17-19 | summer on: 11-17
    mid = np.where(summer, morning | evening, midday)       # winter mid: 11-17      | summer mid: 7-11, 17-19
    period = np.where(on, 2, np.where(mid, 1, 0))           # 0 off, 1 mid, 2 on
    # bucket: add 3 in summer (True counts as 1), so summer periods are 3-5 and winter periods 0-2
    df["tou_bucket"] = period + 3 * summer
    # price: look up the period in TOU_PRICE (index 0 = off, 1 = mid, 2 = on); same prices in both seasons
    df["price_per_kwh"] = np.array(TOU_PRICE)[period]
    return df


def build_hourly():
    """Combine demand, solar and prices into one table with a row for every hour of the year.

    Inputs: none (reads DEMAND_CSV and PV_CSV through load_demand and load_pv)
    Output: DataFrame with 8760 rows, ordered Jan 1 00:00 -> Dec 31 23:00, index "t" = 0-8759, columns:
              timestamp       original date/time of the demand reading (start of the hour)
              demand_kw       average campus demand in that hour (kW)
              cf_y1-cf_y3     solar capacity factor in that hour for each PV scenario (0-1)
              tou_bucket      season + price period (0-5), see add_tou
              price_per_kwh   grid price in that hour ($/kWh)
    main() saves it as processed/model_hourly.csv and uses it to pick the representative days.
    """
    demand = load_demand(DEMAND_CSV)                # 8760 hourly demand values
    pv = load_pv(PV_CSV)                            # 8760 hourly capacity factors (3 scenarios)

    # demand is Oct 2025 - Sep 2026; PV is a Jan-Dec typical year -> match on (month, day, hour)
    # The two files cover different calendar years, so the year is ignored: e.g. demand on Oct 1, 2025 at 13:00
    # is paired with the solar value for Oct 1 at 13:00.
    df = demand.reset_index()                       # timestamp becomes a normal column
    df["month"], df["day"], df["hour"] = df.timestamp.dt.month, df.timestamp.dt.day, df.timestamp.dt.hour
    # add the solar columns to the demand rows with the same (month, day, hour).
    # validate="one_to_one" stops with an error if any (month, day, hour) appears twice in either table.
    df = df.merge(pv, on=["month", "day", "hour"], how="left", validate="one_to_one")
    # every demand hour must have found a solar value (no blanks)
    assert df[SCEN].notna().all().all(), "PV/demand alignment left gaps"
    # Reorder Jan 1 -> Dec 31, so Jan-Sep 2026 comes first and Oct-Dec 2025 last.
    # The timestamp column keeps its original year, so it jumps from Sep 30, 2026 back to Oct 1, 2025.
    df = df.sort_values(["month", "day", "hour"]).reset_index(drop=True)    # Jan 1 -> Dec 31
    df.index.name = "t"                             # t = hour of the year, 0 (Jan 1 00:00) to 8759 (Dec 31 23:00)
    df = add_tou(df)                                # add tou_bucket and price_per_kwh
    # keep only the columns the next steps use (month/day/hour helper columns are dropped)
    return df[["timestamp", "demand_kw"] + SCEN + ["tou_bucket", "price_per_kwh"]]


# =============================================================================
# REPRESENTATIVE DAYS
# =============================================================================
def representative_days(df, k):
    """k representative days. Demand and PV = cluster average (annual totals preserved exactly);
    the peak-demand day is forced in as its own real day; price/bucket come from the cluster's medoid.
    Also returns day_map: the final p of every real day (day 0 = Jan 1), used by stress_test.py.

    Why: solving the model for all 8760 hours x 25 years is too large, so the year is replaced by k typical
    days. Each representative day p has a weight = number of real days it stands for (weights sum to 365);
    the model multiplies each day's hourly results by its weight to get yearly totals.

    Inputs: df - the 8760-hour table from build_hourly (rows Jan 1 00:00 -> Dec 31 23:00)
            k  - number of representative days (K_REP_DAYS = 12), including the peak day
    Output: rep     - k x 24 rows: p (day 0..k-1, in calendar order), h (hour 0-23), weight, demand_kw,
                      cf_y1-cf_y3, tou_bucket, price_per_kwh  -> saved as processed/rep_periods.csv
            day_map - 365 rows: day (0 = Jan 1) and the p it was assigned to -> processed/day_map.csv
    """
    # STEP 1: reshape each column into a 365 x 24 table (one row per day, one column per hour)
    cols = ["demand_kw", "price_per_kwh", "tou_bucket"] + SCEN
    M = {c: df[c].values.reshape(365, 24) for c in cols}
    # STEP 2: describe each day by a row of numbers for k-means to compare.
    # z() rescales a table to mean 0 and standard deviation 1, so kW, $/kWh and CF count equally despite units.
    z = lambda a: (a - a.mean()) / a.std()
    # each day = 24 demand + 24 price + 3 x 24 solar values (120 numbers). The three solar scenarios are divided
    # by sqrt(3) so that together they count about as much as demand or price alone, not three times as much.
    X = np.hstack([z(M["demand_kw"]), z(M["price_per_kwh"])] + [z(M[c]) / np.sqrt(3) for c in SCEN])

    # STEP 3: keep the peak-demand day as its own representative day (weight 1), so the model still sees
    # the highest hourly demand (important for the grid limit). Averaging it with other days would hide it.
    peak = int(M["demand_kw"].max(axis=1).argmax())    # day with the highest single-hour demand
    rest = np.array([i for i in range(365) if i != peak])
    label = np.full(365, k - 1) # cluster k-1 = the peak day alone
    # STEP 4: k-means groups the other 364 days into k-1 clusters of similar days.
    # n_init=50: try 50 random starts and keep the best; random_state=0: same result every run.
    label[rest] = KMeans(k - 1, n_init=50, random_state=0).fit(X[rest]).labels_

    # STEP 5: build one representative day per cluster
    parts = []
    for c in range(k):
        m = np.where(label == c)[0]                 # the real days in cluster c
        # "medoid" = the real day closest to the cluster's average day (distance measured on X)
        med = m[np.argmin(np.linalg.norm(X[m] - X[m].mean(axis=0), axis=1))]
        parts.append((med, c, pd.DataFrame({
            "h": range(24), "weight": len(m),       # weight = number of real days in the cluster
            # demand and solar = hour-by-hour average over the cluster's days.
            # weight x average = sum over those days, so the yearly demand and solar totals are kept exactly.
            "demand_kw": M["demand_kw"][m].mean(axis=0),
            **{s: M[s][m].mean(axis=0) for s in SCEN},
            # price and bucket are copied from the medoid day instead of averaged, so each hour keeps a real
            # TOU price (0.091 / 0.146 / 0.189) rather than a mix of winter and summer periods.
            "tou_bucket": M["tou_bucket"][med].astype(int),
            "price_per_kwh": M["price_per_kwh"][med]})))
    # STEP 6: number the representative days in calendar order of their medoid (p = 0 is the earliest)
    parts.sort(key=lambda x: x[0])                                # chronological
    rep = pd.concat([d.assign(p=i) for i, (_, _, d) in enumerate(parts)], ignore_index=True)
    # k-means label c -> final p (after the chronological re-sort), then look up every real day
    p_of_label = {c: i for i, (_, c, _) in enumerate(parts)}
    day_map = pd.DataFrame({"day": range(365), "p": [p_of_label[c] for c in label]})
    return rep[["p", "h", "weight", "demand_kw"] + SCEN + ["tou_bucket", "price_per_kwh"]], day_map

def representative_days_sequential(df, k=12, add_peak_day=False):
    """k representative days built from consecutive blocks of the year (no clustering).
    k == 12 -> one rep day per calendar month (weights = 31, 28, 31, ...).
    other k -> k contiguous, near-equal blocks of the 365 days (np.array_split).
    Demand and PV = block average (annual totals preserved exactly); price/bucket come from the
    block's medoid day (identical for every day in a month, since the TOU schedule is seasonal).
    add_peak_day=True removes the peak-demand day from its block and appends it as an extra
    period (k + 1 periods total, weight 1), so the peak isn't averaged away.

    Why: the peak objective needs to know which representative day is which month (it only counts
    Jun-Sep, 16:00-19:00). k-means days mix dates from different months, so this version is used instead.

    Inputs: df           - the 8760-hour table from build_hourly (rows Jan 1 -> Dec 31; timestamp must be a date)
            k            - number of blocks (K_SEQ_DAYS = 12)
            add_peak_day - True adds the peak day as an extra period (SEQ_ADD_PEAK_DAY, currently False)
    Output: rep - k x 24 rows (p, h, weight, demand_kw, cf_y1-cf_y3, tou_bucket, price_per_kwh), p = 0 is
                  January ... p = 11 is December -> saved as processed/rep_periods_sequential.csv
    Note: with the defaults the peak day is averaged into its month, so the highest hourly demand the model sees
    is about 14,231 kW instead of the real 16,534 kW (k-means version). The 22,000 kW grid limit is therefore
    easier to meet with this file, which is likely why no peak-objective run in the sensitivity analysis was
    infeasible, while the cost and grid runs (k-means file) were at the tightest grid limit and highest growth.
    """
    # STEP 1: reshape each column into a 365 x 24 table (one row per day, one column per hour)
    cols = ["demand_kw", "price_per_kwh", "tou_bucket"] + SCEN
    M = {c: df[c].values.reshape(365, 24) for c in cols}

    # STEP 2: split the 365 days into blocks of consecutive days ("groups" = list of day numbers per block)
    if k == 12:
        # one block per calendar month; the month is read from each day's first hour
        month = df["timestamp"].dt.month.values.reshape(365, 24)[:, 0]   # month of each day (rows are Jan 1 -> Dec 31)
        groups = [np.where(month == m)[0] for m in range(1, 13)]
    else:
        # k blocks of (almost) equal length, e.g. k = 5 -> 73 days each
        groups = np.array_split(np.arange(365), k)

    # STEP 3 (optional): take the peak-demand day out of its block and add it as its own last block
    if add_peak_day:
        peak = int(M["demand_kw"].max(axis=1).argmax())    # day with the highest single-hour demand
        groups = [g[g != peak] for g in groups] + [np.array([peak])]

    # STEP 4: build one representative day per block
    parts = []
    for p, m in enumerate(groups):                  # p = block number, m = the real days in it
        # medoid = the real day whose 24 prices are closest to the block's average prices
        # (unlike the k-means version, only price is used here)
        price = M["price_per_kwh"][m]
        med = m[np.argmin(np.linalg.norm(price - price.mean(axis=0), axis=1))]   # most representative price pattern
        parts.append(pd.DataFrame({
            "p": p, "h": range(24), "weight": len(m),   # weight = days in the block (e.g. 31 for January)
            # demand and solar = hour-by-hour average over the block; weight x average = block total
            "demand_kw": M["demand_kw"][m].mean(axis=0),
            **{s: M[s][m].mean(axis=0) for s in SCEN},
            # price and bucket copied from the medoid day (every day in a month has the same TOU schedule anyway)
            "tou_bucket": M["tou_bucket"][med].astype(int),
            "price_per_kwh": M["price_per_kwh"][med]}))
    # STEP 5: stack the blocks into one table (already in calendar order)
    rep = pd.concat(parts, ignore_index=True)
    return rep[["p", "h", "weight", "demand_kw"] + SCEN + ["tou_bucket", "price_per_kwh"]]


def check(df, rep):
    """Check that the representative days give the same yearly numbers as the full 8760-hour year.

    Inputs: df  - the full year from build_hourly (8760 rows)
            rep - representative days (from representative_days or representative_days_sequential)
    Output: nothing returned; prints a table with each measure for the full year, for the representative days,
            and the % error between them. It only reports: it does not stop the script if an error is large.
    Representative-day totals = sum over all rows of weight x hourly value (weight = days each day stands for).
    """
    w = rep["weight"]
    rows = {
        # yearly energy use: sum of hourly kW (= kWh per hour); / 1e6 -> GWh
        "annual demand (GWh)": (df.demand_kw.sum() / 1e6, (w * rep.demand_kw).sum() / 1e6),
        # cost of buying ALL demand from the grid at TOU prices (no solar, no battery); / 1e6 -> $M.
        # Checks that the prices stay matched to the right hours after demand was averaged.
        "grid-only cost ($M)": ((df.demand_kw * df.price_per_kwh).sum() / 1e6,
                                (w * rep.demand_kw * rep.price_per_kwh).sum() / 1e6),
        # highest single hour; / 1e3 -> MW. Averaging days can lower it (matters for the grid limit)
        "peak demand (MW)": (df.demand_kw.max() / 1e3, rep.demand_kw.max() / 1e3)}
    # solar yield per scenario: sum of hourly capacity factors = kWh produced per kW of PV in a year
    rows.update({f"{s} yield (kWh/kW)": (df[s].sum(), (w * rep[s]).sum()) for s in SCEN})
    # one row per measure, columns "full year" and "rep. days"
    out = pd.DataFrame(rows, index=["full year", "rep. days"]).T
    # error % = (rep. days / full year - 1) x 100; negative = the representative days underestimate it
    out["error %"] = 100 * (out["rep. days"] / out["full year"] - 1)
    print(out.round(3).to_string())


# =============================================================================
# MAIN
# =============================================================================
def main():
    """Run the whole data preparation: python prepare_data.py
    Writes 5 files to processed/ (overwriting old ones) and prints the check() tables."""
    OUT_DIR.mkdir(exist_ok=True)                    # create processed/ if it does not exist

    # build the full year, then the two sets of representative days
    df = build_hourly()
    rep, day_map = representative_days(df, K_REP_DAYS)
    rep_seq = representative_days_sequential(df, K_SEQ_DAYS, add_peak_day=SEQ_ADD_PEAK_DAY)

    # save the tables; then check each day_map count equals that rep day's weight
    df.to_csv(OUT_DIR / "model_hourly.csv")
    rep.to_csv(OUT_DIR / "rep_periods.csv", index=False)
    rep_seq.to_csv(OUT_DIR / "rep_periods_sequential.csv", index=False)
    day_map.to_csv(OUT_DIR / "day_map.csv", index=False)
    assert (day_map.p.value_counts().sort_index().values == rep.groupby("p").weight.first().values).all(), \
        "day_map does not match the rep-day weights"

    # input parameters + derived year-by-year values -> parameters.json (read by microgrid_model.py)
    params = {**PARAMS, **derive_params(PARAMS, df)}
    with open(OUT_DIR / "parameters.json", "w") as f:
        json.dump(params, f, indent=2)

    # summary of what was saved, then the full-year vs representative-day comparison for both versions
    print(f"Saved model_hourly.csv ({len(df)} rows), rep_periods.csv ({K_REP_DAYS} days), "
          f"rep_periods_sequential.csv ({rep_seq['p'].nunique()} periods), day_map.csv "
          f"and parameters.json to {OUT_DIR}\n")
    print("K-means representative days:")
    check(df, rep)
    print("\nSequential representative days:")
    check(df, rep_seq)


if __name__ == "__main__":
    main()