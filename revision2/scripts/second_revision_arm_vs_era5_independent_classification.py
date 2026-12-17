import os
import glob
import pickle
import numpy as np
import pandas as pd
import xarray as xr
from sklearn.preprocessing import QuantileTransformer

# ======================================================================
# SECOND REVISION -- ARM-CLASSIFIED vs. ERA5-CLASSIFIED HUMIDITY STRUCTURE
# AT THE ARM SGP CENTRAL FACILITY (independent classifications)
#
# Two complete versions of the analysis, each with its OWN classification
# and its OWN humidity, using the paper's definitions in both:
#
#   ARM version:  observed soil moisture (Oklahoma Mesonet, via okmsoilX1,
#                 stations within RADIUS_KM of the CF), sounding-based CTP
#                 and HI_low (11:30 LST launch), observed hourly
#                 precipitation (gpdf.pdkl, Gaoyun's CF-area product), and
#                 radiosonde ABL/LT water vapor at ~0, 6, 12, 18 LST.
#   ARM ABL is saved two ways: "abl" (925-800 hPa, the paper's layer at the
#   CF, where the surface lies below 925 hPa) and "abl_sfc" (from the
#   sounding's surface level up to 800 hPa); the plotting cell toggles.
#   ERA5 version: the ERA5 grid cell nearest the CF, grid-point
#                 classification (no regional rule), ERA5 ABL/LT water
#                 vapor (LT-corrected cache) at 0, 6, 12, 18 LST.
#
# Paper definitions applied to the ARM data:
#   SMI = (0.25*VWC5 + 0.75*VWC25 - theta_pwp) / (theta_cap - theta_pwp),
#         6-12 LST means, dry < 0.3, wet > 0.7 (ERA5 soil parameters at
#         each station's cell, as in the station comparison); averaged over
#         stations within RADIUS_KM of the CF.
#   CTP   = R_d * int (T_parcel - T_env) dln p over 1-3 km AGL, parcel lifted
#           moist-adiabatically from 1 km AGL (same as the ERA5 script).
#   HI_low = (T - Td)_500 m + (T - Td)_1500 m AGL.
#   Anomalies: normal scores within each calendar day across years
#           (CONFIRM this matches the ERA5 master's standardization).
#   Dry coupling: SMI < 0.3 & CTP anomaly > 0; wet: SMI > 0.7 & HI_low anomaly < 0.
#   APE: zero precip 0-6 LST, afternoon (14-20) > 2 x morning (6-13) and
#        > evening (21-23), peak hour in 14-20 LST, peak >= 0.3 mm/h.
#   Controls: coupling & not APE & zero precip 0-6 LST.
#
# TWO APE DEFINITIONS are computed for BOTH versions (column "definition"
# in the outputs; the plotting cell toggles between them):
#   "strict": the paper's criteria above.
#   "loose":  the paper's criteria WITHOUT the zero 0-6 LST precipitation
#             screen (afternoon > 2 x morning and > evening, peak hour in
#             14-20 LST, peak >= 0.3 mm/h); controls = coupling & not APE
#             (no 0-6 LST screen). For ERA5 this is the APE_orig column of
#             the master; the script checks that every strict APE is also
#             a loose APE.
#
# Period: 2001-2018 (precipitation ends Sept 2018), May 1 - Sept 29.
# Writes to a new folder; refuses to overwrite.
# ======================================================================

HOME = os.path.expanduser("~")
SOUNDINGS_PKL = os.path.join(HOME, "soundings_ctp_hilow.pkl")
PRECIP_PKL = os.path.join(HOME, "gpdf.pdkl")
SM_BUNDLE = os.path.join(HOME, "sensitivity_analyses", "independent_soil_moisture_validation_domain_wide", "era5_vwc_vs_arm_domain_wide_plotdata.pkl")
SONDE_DIR = "/data/rong1/climate_fu/Data/DOEARM/sgp/sondewnpn"
ERA5_MASTER = os.path.join(HOME, "master_1979_2025_revised_smi_ape_zero_precip.pkl")
ERA5_Q_CACHE = os.path.join(HOME, "sensitivity_analysis_cache", "diurnal_q_df_terrain_masked_lt800.pkl")
ERA5_LOOSE_APE_COL = "APE_orig"
DEFINITIONS = ("strict", "loose")
GROUPS = ("dry", "wet", "dryc", "wetc")

OUT_DIR = os.path.join(HOME, "sensitivity_analyses", "arm_vs_era5_independent_classification")
os.makedirs(OUT_DIR, exist_ok=True)
OUT_DAYS = os.path.join(OUT_DIR, "classified_days.csv")
OUT_HUM = os.path.join(OUT_DIR, "humidity_long.csv")
for p in (OUT_DAYS, OUT_HUM):
    if os.path.exists(p):
        raise FileExistsError(f"{p} already exists -- rename or delete it first.")

CF_LAT, CF_LON = 36.605, -97.485
RADIUS_KM = 50.0          # soil moisture footprint (toggle)
YEAR_START, YEAR_STOP = 2001, 2018
SMI_DRY, SMI_WET = 0.3, 0.7
PEAK_MIN = 0.3            # mm/h
ZERO_EPS = 1e-6
# Hour windows as INDICES into the 24 hourly values, matching the ERA5
# master (era5_apes.ipynb, is_ape): ERA5 values are labeled by the END of
# each hour (1-24 LST), so daily_precip index i = accumulation from i to i+1
# LST, and the labels morning 6-13, afternoon 14-20, evening 21-24 become
# indices 5-12, 13-19, 20-23; the 0-6 LST screen is indices 0-5. The ARM
# all_hours index i is assumed to be the same (hour starting at i LST).
EARLY = range(0, 6)       # 00-06 LST
MORNING = range(5, 13)    # labels 6-13 (05-13 LST)
AFTERNOON = range(13, 20) # labels 14-20 (13-20 LST)
EVENING = range(20, 24)   # labels 21-24 (20-24 LST)
PEAK_IDX = (13, 19)       # peak hour label 14-20
SONDE_HOURS = [0, 6, 12, 18]
MAX_OFFSET_MIN = 60
LEVELS_HPA = np.array([600, 650, 700, 750, 775, 800, 825, 850, 875, 900, 925], dtype=float)
G = 9.81
RD = 287.05


def in_period(idx):
    idx = pd.DatetimeIndex(idx)
    return (idx.year >= YEAR_START) & (idx.year <= YEAR_STOP) & idx.month.isin([5, 6, 7, 8, 9]) & ~((idx.month == 9) & (idx.day == 30))


def hav_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi, dlam = p2 - p1, np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlam / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


def normal_scores_by_calendar_day(s):
    out = pd.Series(np.nan, index=s.index)
    key = s.index.strftime("%m-%d")
    for k in np.unique(key):
        sel = (key == k) & s.notna().values
        if sel.sum() < 3:
            continue
        x = s[sel].values.reshape(-1, 1)
        qt = QuantileTransformer(output_distribution="normal", n_quantiles=int(sel.sum()))
        out[sel] = qt.fit_transform(x).ravel()
    return out


# ======================================================================
# 1. ARM classification
# ======================================================================
# --- precipitation (hourly, LST) ---
pdf = pd.read_pickle(PRECIP_PKL)
pdf.index = pd.DatetimeIndex(pdf.index).normalize()
pdf = pdf[in_period(pdf.index)]
hrs = np.stack(pdf["all_hours"].values).astype(float)  # (days, 24) mm/h
early = hrs[:, list(EARLY)].sum(axis=1)
morning = hrs[:, list(MORNING)].sum(axis=1)
afternoon = hrs[:, list(AFTERNOON)].sum(axis=1)
evening = hrs[:, list(EVENING)].sum(axis=1)
peak_hr = np.argmax(hrs, axis=1)
peak_amt = hrs.max(axis=1)
zero06 = early <= ZERO_EPS
ape_loose = (afternoon >= 2 * morning) & (afternoon > evening) & (peak_hr >= PEAK_IDX[0]) & (peak_hr <= PEAK_IDX[1]) & (peak_amt >= PEAK_MIN)
ape_strict = ape_loose & zero06
precip = pd.DataFrame({"zero06": zero06, "APE_strict": ape_strict, "APE_loose": ape_loose}, index=pdf.index)
print(f"ARM precip days: {len(precip):,}; APEs: strict {int(ape_strict.sum())}, loose {int(ape_loose.sum())} "
      f"(stored Wang-style APE flag: {int(pdf['APE'].sum())})")

# --- soil moisture (Mesonet stations within RADIUS_KM of the CF) ---
with open(SM_BUNDLE, "rb") as f:
    ml = pickle.load(f)["merged_long"]
ml["date"] = pd.to_datetime(ml["date"]).dt.normalize()
ml["dist_km"] = hav_km(CF_LAT, CF_LON, ml["station_lat"].values, ml["station_lon"].values)
ml = ml[ml["dist_km"] <= RADIUS_KM].copy()
ml["smi"] = (0.25 * ml["vwc_5cm"] + 0.75 * ml["vwc_25cm"] - ml["theta_pwp"]) / (ml["theta_cap"] - ml["theta_pwp"])
print(f"Mesonet stations within {RADIUS_KM:.0f} km of the CF: {ml['station_number'].nunique()} "
      f"({sorted(ml.groupby('station_number')['dist_km'].first().round(0).astype(int).tolist())} km)")
smi = ml.groupby("date")["smi"].mean()

# --- CTP and HI_low from the 11:30 LST soundings (paper's height-based definitions) ---
import metpy.calc as mpcalc
from metpy.units import units

snd = pd.read_pickle(SOUNDINGS_PKL)
snd.index = pd.DatetimeIndex(snd.index).normalize()
snd = snd[in_period(snd.index)]


def ctp_hilow(row):
    z = np.asarray(row["interp_alt"], float)
    agl = z - z[0]
    T = np.asarray(row["interp_temp"], float)
    Td = np.asarray(row["interp_dp"], float)
    P = np.asarray(row["interp_pres"], float)
    hi = (np.interp(500, agl, T) - np.interp(500, agl, Td)) + (np.interp(1500, agl, T) - np.interp(1500, agl, Td))
    lay = (agl >= 1000) & (agl <= 3000)
    cal_p, cal_t = P[lay], T[lay]
    low = agl <= 4000
    if lay.sum() < 5 or not (np.all(np.isfinite(cal_p)) and np.all(np.isfinite(cal_t))):
        return np.nan, hi
    if cal_p[0] <= cal_p[-1]:
        cal_p, cal_t = cal_p[::-1], cal_t[::-1]
    p0, ptop = np.nanmax(P[low]), np.nanmin(P[low])
    p_level = np.arange(p0, ptop, -2.0)
    moist = mpcalc.moist_lapse(pressure=p_level * units.hPa, temperature=cal_t[0] * units.degC,
                               reference_pressure=cal_p[0] * units.hPa).to("degC").magnitude
    cal_moist = np.interp(cal_p[::-1], p_level[::-1], moist[::-1])[::-1]
    ctp = RD * np.trapz((cal_moist - cal_t)[::-1], np.log(cal_p)[::-1])
    return ctp, hi


print("Computing CTP and HI_low from soundings...")
first = snd.iloc[0]
print(f"  [check] interp_alt starts at {np.asarray(first['interp_alt'])[0]:.0f} m, spacing "
      f"{np.median(np.diff(np.asarray(first['interp_alt'], float))):.0f} m (treated as height; AGL = alt - first level)")
vals = [ctp_hilow(r) for _, r in snd.iterrows()]
snd["ctp_new"] = [v[0] for v in vals]
snd["hilow_new"] = [v[1] for v in vals]
print(f"  [check] correlation with stored values: CTP r={snd[['ctp', 'ctp_new']].astype(float).corr().iloc[0, 1]:.2f}, "
      f"HI_low r={snd[['hilow', 'hilow_new']].astype(float).corr().iloc[0, 1]:.2f}")
snd["ctp_z"] = normal_scores_by_calendar_day(snd["ctp_new"].astype(float))
snd["hilow_z"] = normal_scores_by_calendar_day(snd["hilow_new"].astype(float))

# --- combine ---
arm = precip.join(smi.rename("smi"), how="inner").join(snd[["ctp_z", "hilow_z"]], how="inner")
arm["drycoupling"] = (arm["smi"] < SMI_DRY) & (arm["ctp_z"] > 0)
arm["wetcoupling"] = (arm["smi"] > SMI_WET) & (arm["hilow_z"] < 0)


def classify(dc, wc, ape, z06, definition):
    screen = z06 if definition == "strict" else np.ones(len(ape), dtype=bool)
    return pd.DataFrame({"dry": dc & ape, "wet": wc & ape, "dryc": dc & ~ape & screen, "wetc": wc & ~ape & screen})


arm_cls = {d: classify(arm["drycoupling"].values, arm["wetcoupling"].values, arm[f"APE_{d}"].values.astype(bool),
                       arm["zero06"].values.astype(bool), d).set_index(arm.index) for d in DEFINITIONS}
print(f"\nARM days with precip, soil moisture, and soundings: {len(arm):,} "
      f"(dry coupling {int(arm['drycoupling'].sum())}, wet coupling {int(arm['wetcoupling'].sum())})")
for d in DEFINITIONS:
    print(f"  ARM {d}: " + ", ".join(f"{g} {int(arm_cls[d][g].sum())}" for g in GROUPS))

# ======================================================================
# 2. ERA5 classification at the cell nearest the CF (grid-point)
# ======================================================================
ERA5_LAT = round(round(CF_LAT * 4) / 4, 2)
ERA5_LON = round(round(CF_LON * 4) / 4, 2)
print(f"\nERA5 cell nearest the CF: {ERA5_LAT}N, {ERA5_LON}E")
em = pd.read_pickle(ERA5_MASTER)[["date", "latitude", "longitude", "APE", ERA5_LOOSE_APE_COL, "drycoupling", "wetcoupling", "precip_0_6"]]
em = em[(em["latitude"].round(2) == ERA5_LAT) & (em["longitude"].round(2) == ERA5_LON)].copy()
em["date"] = pd.to_datetime(em["date"]).dt.normalize()
em = em.set_index("date")
em = em[in_period(em.index)]
z06 = (em["precip_0_6"] <= ZERO_EPS).values
e_strict = em["APE"].astype(bool).values
e_loose = em[ERA5_LOOSE_APE_COL].astype(bool).values
print(f"  [check] ERA5 strict APEs that are also loose APEs: {int((e_strict & e_loose).sum())} of {int(e_strict.sum())} "
      f"(should be all, if {ERA5_LOOSE_APE_COL} is the loose definition)")
era_cls = {}
for d, ape in (("strict", e_strict), ("loose", e_loose)):
    era_cls[d] = classify(em["drycoupling"].astype(bool).values, em["wetcoupling"].astype(bool).values, ape, z06, d).set_index(em.index)
    print(f"  ERA5 {d}: " + ", ".join(f"{g} {int(era_cls[d][g].sum())}" for g in GROUPS))

# ======================================================================
# 3. Humidity: radiosondes (all launches) and ERA5
# ======================================================================
def q_from_td(p_hpa, td_c):
    e = 6.112 * np.exp(17.67 * td_c / (td_c + 243.5))
    return 0.622 * e / (p_hpa - 0.378 * e)


def layer_iwv(q_lev, top, bottom):
    m = (LEVELS_HPA >= top) & (LEVELS_HPA <= bottom)
    return float(np.trapz(q_lev[m], LEVELS_HPA[m] * 100.0) / G)


def sfc_layer_iwv(p_obs, td_obs, top=800.0):
    """Water vapor from the sounding's surface (highest-pressure valid
    level) up to `top` hPa, integrated on the observed levels plus `top`."""
    p_sfc = float(p_obs.max())
    if p_sfc <= top:
        return np.nan
    sel = p_obs > top
    p_lay = np.append(p_obs[sel], top)
    td_lay = np.append(td_obs[sel], np.interp(np.log(top), np.log(p_obs), td_obs))
    order = np.argsort(p_lay)
    q_lay = q_from_td(p_lay[order], td_lay[order])
    return float(np.trapz(q_lay, p_lay[order] * 100.0) / G)


arm_days = set().union(*[set(arm_cls[d].index[arm_cls[d].any(axis=1)]) for d in DEFINITIONS])
files = sorted(glob.glob(os.path.join(SONDE_DIR, "*.cdf")) + glob.glob(os.path.join(SONDE_DIR, "*.nc")))
print(f"\nSounding files: {len(files):,}")
rows, n_fail = [], 0
for f in files:
    parts = os.path.basename(f).split(".")
    try:
        t_lst = pd.Timestamp(f"{parts[2]} {parts[3][:2]}:{parts[3][2:4]}") - pd.Timedelta(hours=6)
    except Exception:
        continue
    target = None
    for h in SONDE_HOURS:
        for shift in (0, 1):
            nominal = t_lst.normalize() + pd.Timedelta(days=shift) + pd.Timedelta(hours=h)
            if abs((t_lst - nominal).total_seconds()) / 60 <= MAX_OFFSET_MIN:
                target = (nominal.normalize(), h)
    if target is None or target[0] not in arm_days:
        continue
    try:
        ds = xr.open_dataset(f, decode_times=False)
        p = np.asarray(ds["pres"].values, float)
        td = np.asarray(ds["dp"].values, float)
        ds.close()
    except Exception:
        n_fail += 1
        continue
    ok = np.isfinite(p) & np.isfinite(td) & (p > 0) & (td > -90) & (td < 40)
    p, td = p[ok], td[ok]
    if len(p) < 20 or p.min() > 600 or p.max() < 925:
        n_fail += 1
        continue
    pu, iu = np.unique(p, return_index=True)
    q_lev = q_from_td(LEVELS_HPA, np.interp(np.log(LEVELS_HPA), np.log(pu), td[iu]))
    rows.append({"date": target[0], "hour_lst": target[1], "abl": layer_iwv(q_lev, 800, 925),
                 "abl_sfc": sfc_layer_iwv(pu, td[iu]), "p_sfc": float(pu.max()), "lt": layer_iwv(q_lev, 600, 800)})
sonde = pd.DataFrame(rows).drop_duplicates(subset=["date", "hour_lst"])
print(f"  matched soundings on ARM-classified days: {len(sonde):,} (read/QC failures: {n_fail})")
print(f"  [info] sounding surface pressure: median {sonde['p_sfc'].median():.0f} hPa; "
      f"ABL surface-800 vs 925-800 (median): {sonde['abl_sfc'].median():.2f} vs {sonde['abl'].median():.2f} kg m-2")

dq = pd.read_pickle(ERA5_Q_CACHE)
dq = dq[(dq["latitude"].round(2) == ERA5_LAT) & (dq["longitude"].round(2) == ERA5_LON)].copy()
dq["date"] = pd.to_datetime(dq["date"]).dt.normalize()
dq = dq.set_index("date")
era_rows = []
era_days = sorted(set().union(*[set(era_cls[d].index[era_cls[d].any(axis=1)]) for d in DEFINITIONS]))
for d in era_days:
    if d not in dq.index:
        continue
    bl = np.asarray(dq.loc[d, "diurnal_bl_q"])
    lt = np.asarray(dq.loc[d, "diurnal_lt_q"])
    for h in SONDE_HOURS:
        era_rows.append({"date": d, "hour_lst": h, "abl": float(bl[h // 3]), "abl_sfc": np.nan, "p_sfc": np.nan, "lt": float(lt[h // 3])})
era_hum = pd.DataFrame(era_rows)

# ======================================================================
# 4. Save: day classifications and a long humidity table
# ======================================================================
long, days_out = [], []
for d in DEFINITIONS:
    for src, cls, hum in (("ARM", arm_cls[d], sonde), ("ERA5", era_cls[d], era_hum)):
        days_out.append(cls.assign(source=src, definition=d).rename_axis("date").reset_index())
        for g in GROUPS:
            sub = hum[hum["date"].isin(cls.index[cls[g]])].copy()
            sub["source"] = src
            sub["category"] = g
            sub["definition"] = d
            long.append(sub)
long = pd.concat(long, ignore_index=True)
long.to_csv(OUT_HUM, index=False)
pd.concat(days_out, ignore_index=True).to_csv(OUT_DAYS, index=False)

for d in DEFINITIONS:
    print(f"\n[{d}] days per group with humidity (ARM / ERA5 / classified the same by both):")
    for g in GROUPS:
        sel = (long["definition"] == d) & (long["category"] == g)
        na = long[sel & (long["source"] == "ARM")]["date"].nunique()
        ne = long[sel & (long["source"] == "ERA5")]["date"].nunique()
        both = len(set(arm_cls[d].index[arm_cls[d][g]]) & set(era_cls[d].index[era_cls[d][g]]))
        print(f"  {g}: ARM {na} | ERA5 {ne} | both {both}")
print(f"\nSaved: {OUT_HUM}\nSaved: {OUT_DAYS}")