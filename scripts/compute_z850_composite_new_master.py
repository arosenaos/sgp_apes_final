import os
import glob
import pickle
import numpy as np
import pandas as pd
import xarray as xr
# ======================================================================
# 850 hPa geopotential height composite on the NEW master
# (master_w_sp_1979_2025_revised_smi_ape_zero_precip.pkl), using the SAME
# day-level regime classification as the wind and z500 composite scripts:
# a day is "dry-preferred" if >20 dry APEs occurred domain-wide and 0 wet
# APEs did (vice versa for wet-preferred).
#
# Recreates the former "Figure 6/7/8" 850 hPa geopotential height panel
# that was moved to supplementary during the Figures 6-8 consolidation
# (R1 comment 22). Per era5_geopotential-2.ipynb (the notebook that
# produced the ORIGINAL 850 hPa figure), this is the absolute composite
# height (like z500), NOT a standardized anomaly -- that notebook's
# "composite anomalies" cell was a separate, unused diagnostic; the
# actual saved/captioned figure was the absolute-height version.
#
# *** CORRECTED DATA SOURCE (see era5_geopotential-2.ipynb, cell 5) ***
# Unlike z500, which needed an OLD (1979-2024, ERA5_1deg/geopotential)
# + NEW (2024-2025, era5_sl_500_geopotential_full_us_2024_and_2025)
# merge, 850 hPa geopotential in this project already lives in a SINGLE,
# already-complete archive:
#   ~/data/era5sgp/era5_sl_850_geopotential_full_us
# (no year-range suffix -- this is what the original notebook loaded
# directly, with no old/new split at all). This script therefore does
# NOT attempt an OLD+NEW merge -- it loads this archive directly and
# prints the actual time range covered so you can confirm it extends
# through the full 1979-2025 study period before trusting the composite.
# If it turns out this archive stops short of 2025, that's a real gap to
# fill (a separate download), but there's no indication of that in the
# original notebook -- it was used there with no such caveat.
#
# EXTENDED beyond the original: computes all 8 three-hourly LST slots
# (0,3,6,9,12,15,18,21), matching the wind/z500 figures' format, rather
# than only the 0 LST slot the original notebook plotted.
#
# Terrain masking: UNLIKE z500 (~5500 m, expected to mask ~0 gridpoints),
# 850 hPa (~1500 m) sits close to or below the surface across parts of
# the SGP domain, so a non-negligible number of gridpoints are expected
# to be masked here (confirmed elsewhere in this project: 109/1517
# domain gridpoints have average_sp < 850 hPa). NOTE: the ORIGINAL
# notebook did NOT terrain-mask the geopotential composites at all --
# this is an intentional addition for consistency with every other
# composite in the project, not a reproduction of the original's exact
# methodology. Flag this to the reader if it changes the figure
# noticeably from the original submission's version.
# ======================================================================
HOME = os.path.expanduser("~")
MASTER_PATH = os.path.join(HOME, "master_w_sp_1979_2025_revised_smi_ape_zero_precip.pkl")
OUT_DIR = os.path.join(HOME, "sensitivity_analyses", "new_master_z850_check")
os.makedirs(OUT_DIR, exist_ok=True)
WARM_MONTHS = [5, 6, 7, 8, 9]
THRESHOLD = 20  # same fixed grid-point threshold used everywhere else
HOURS = [0, 3, 6, 9, 12, 15, 18, 21]
LEVEL_850_PA = 85000.0
START_YEAR, END_YEAR = 1979, 2025
G = 9.81
SGP_LON_MIN, SGP_LON_MAX = -105, -95
SGP_LAT_MIN, SGP_LAT_MAX = 30, 39
GEOPATH_850 = os.path.expanduser("~/data/era5sgp/era5_sl_850_geopotential_full_us")
LAT_SLICE = slice(50, 25)
LON_SLICE_180 = slice(-125, -65)
# ----------------------------------------------------------------------
# STEP 1: classify dry-preferred / wet-preferred days -- IDENTICAL logic
# to the wind and z500 composite scripts.
# ----------------------------------------------------------------------
def daily_counts(master_df):
    master_df = master_df.copy()
    master_df["date"] = pd.to_datetime(master_df["date"])
    n_domain = master_df[["latitude", "longitude"]].drop_duplicates().shape[0]
    dry = master_df.loc[master_df["dryape"] == True, ["date"]].copy()
    wet = master_df.loc[master_df["wetape"] == True, ["date"]].copy()
    dry["date_only"] = dry["date"].dt.normalize()
    wet["date_only"] = wet["date"].dt.normalize()
    dry_counts_raw = dry.groupby("date_only").size()
    wet_counts_raw = wet.groupby("date_only").size()
    candidate_days = pd.Index(sorted(master_df["date"].dt.normalize().unique()))
    dry_counts = dry_counts_raw.reindex(candidate_days, fill_value=0)
    wet_counts = wet_counts_raw.reindex(candidate_days, fill_value=0)
    return candidate_days, dry_counts, wet_counts, n_domain
def classify(dry_counts, wet_counts, threshold):
    dry_preferred = (dry_counts > threshold) & (wet_counts == 0)
    wet_preferred = (wet_counts > threshold) & (dry_counts == 0)
    return dry_preferred, wet_preferred
print(f"Loading new master: {MASTER_PATH}")
master = pd.read_pickle(MASTER_PATH)
candidate_days, dry_counts, wet_counts, n_domain = daily_counts(master)
print(f"  domain grid points: {n_domain}, candidate days: {len(candidate_days)}")
dry_preferred_mask, wet_preferred_mask = classify(dry_counts, wet_counts, THRESHOLD)
dry_days = candidate_days[dry_preferred_mask]
wet_days = candidate_days[wet_preferred_mask]
print(f"  dry-preferred days (>{THRESHOLD} grid pts): {len(dry_days)}")
print(f"  wet-preferred days (>{THRESHOLD} grid pts): {len(wet_days)}")
if len(dry_days) == 0 or len(wet_days) == 0:
    raise SystemExit("One of the regimes has zero qualifying days -- nothing to composite. Aborting.")
# ----------------------------------------------------------------------
# STEP 1b: per-gridpoint average_sp (SGP sub-domain only) -> below-850hPa
# mask. See terrain-masking note above -- this is a deliberate addition
# not present in the original notebook.
# ----------------------------------------------------------------------
if "average_sp" not in master.columns:
    raise ValueError("master is missing 'average_sp' -- cannot terrain-mask. Aborting.")
avg_sp_grid = master.groupby(["latitude", "longitude"], as_index=False)["average_sp"].mean()
n_below_ground = int((avg_sp_grid["average_sp"] < LEVEL_850_PA).sum())
print(f"  [check] {n_below_ground}/{len(avg_sp_grid)} SGP-domain gridpoints have average_sp < "
      f"{LEVEL_850_PA:.0f} Pa (850 hPa below ground)")
# ----------------------------------------------------------------------
# STEP 2: load 850 hPa geopotential height from the single, already-
# complete archive (no OLD+NEW merge needed -- see caveat above).
# ----------------------------------------------------------------------
def standardize_time_level(ds):
    rename_map = {}
    if "valid_time" in ds.coords or "valid_time" in ds.dims:
        rename_map["valid_time"] = "time"
    if "pressure_level" in ds.coords or "pressure_level" in ds.dims:
        rename_map["pressure_level"] = "level"
    return ds.rename(rename_map) if rename_map else ds
def ensure_lon_convention(ds):
    lonmax = float(ds.longitude.max())
    if lonmax > 180:
        ds = ds.assign_coords(longitude=(((ds.longitude + 180) % 360) - 180)).sortby("longitude")
    return ds
def print_grid_info(name, ds):
    lons_raw = np.sort(np.asarray(ds.longitude.values))
    lats_raw = np.sort(np.asarray(ds.latitude.values))
    dlon = float(np.median(np.diff(lons_raw))) if len(lons_raw) > 1 else float("nan")
    dlat = float(np.median(np.diff(lats_raw))) if len(lats_raw) > 1 else float("nan")
    convention = "0-360" if lons_raw.max() > 180 else "-180/180"
    print(f"  [{name}] longitude: {lons_raw.min():.3f} to {lons_raw.max():.3f} "
          f"(convention: {convention}), spacing~{dlon:.4f} deg, n_lon={len(lons_raw)}")
    print(f"  [{name}] latitude:  {lats_raw.min():.3f} to {lats_raw.max():.3f}, "
          f"spacing~{dlat:.4f} deg, n_lat={len(lats_raw)}")
print(f"Loading 850 hPa geopotential from: {GEOPATH_850}")
z850_files = sorted(glob.glob(os.path.join(GEOPATH_850, "*.nc")))
if not z850_files:
    raise FileNotFoundError(f"No .nc files found in: {GEOPATH_850}")
z850 = xr.open_mfdataset(z850_files, combine="by_coords", chunks={"valid_time": 24})
z850 = standardize_time_level(z850)
if "level" in z850.coords:
    available_levels = sorted(np.atleast_1d(z850["level"].values).tolist())
    if 850 not in available_levels:
        raise ValueError(f"850 hPa not found in this archive's available levels ({available_levels}).")
    z850 = z850.sel(level=850)
z850 = z850.drop_vars("expver", errors="ignore")
if "expver" in z850.coords:
    z850 = z850.reset_coords("expver", drop=True)
print("\n[grid diagnostic] native grid, BEFORE any convention normalization:")
print_grid_info("z850", z850)
z850 = ensure_lon_convention(z850)
print("\n[grid diagnostic] grid AFTER longitude-convention normalization:")
print_grid_info("z850", z850)
z850 = z850.sel(latitude=LAT_SLICE, longitude=LON_SLICE_180)
z850["time"] = z850["time"] - pd.Timedelta(hours=6)
if "z" not in z850.data_vars:
    raise KeyError(f"Expected variable 'z' not found. Vars: {list(z850.data_vars)}")
z850["z"] = z850["z"] / G
z850 = z850.where(
    (z850.time.dt.month.isin(WARM_MONTHS)) &
    (z850.time.dt.year >= START_YEAR) & (z850.time.dt.year <= END_YEAR),
    drop=True,
)
print("Loading into memory...")
z850 = z850.load()
actual_start, actual_end = pd.Timestamp(z850.time.min().values), pd.Timestamp(z850.time.max().values)
print(f"  time range actually covered: {actual_start} to {actual_end}")
if actual_end.year < END_YEAR:
    print(f"  [WARNING] archive's data stops at {actual_end.year}, short of the intended "
          f"{END_YEAR} study-period end -- this composite would be missing recent years unless "
          f"a supplementary download is added, unlike what the original notebook's use of this "
          f"same archive implied.")
lons = z850["longitude"].values
lats = z850["latitude"].values
# ----------------------------------------------------------------------
# STEP 2b: below-ground mask on the z850 grid (nearest-neighbor snap
# from the SGP-domain average_sp grid).
# ----------------------------------------------------------------------
def nearest_idx(arr, val):
    return int(np.argmin(np.abs(arr - val)))
below_ground_mask = np.zeros((len(lats), len(lons)), dtype=bool)
for _, row in avg_sp_grid.iterrows():
    if row["average_sp"] < LEVEL_850_PA:
        i = nearest_idx(lats, row["latitude"])
        j = nearest_idx(lons, row["longitude"])
        below_ground_mask[i, j] = True
print(f"  [check] {below_ground_mask.sum()} z850-grid cells marked below-ground")
# ----------------------------------------------------------------------
# STEP 3: per-hour dry/wet composite, matched by calendar day (same
# matching convention as the wind/z500 scripts).
# ----------------------------------------------------------------------
composites = {}
for hr in HOURS:
    print(f"Selecting/compositing hour {hr} LST...")
    ds_hr = z850.sel(time=z850.time.dt.hour == hr)
    day_index = pd.DatetimeIndex(ds_hr.time.values).normalize()
    dry_mask = day_index.isin(dry_days)
    wet_mask = day_index.isin(wet_days)
    n_dry_matched = int(dry_mask.sum())
    n_wet_matched = int(wet_mask.sum())
    print(f"  {hr} LST: matched {n_dry_matched}/{len(dry_days)} dry-preferred days, "
          f"{n_wet_matched}/{len(wet_days)} wet-preferred days")
    matched_days_this_hour = set(day_index)
    missing_dry = sorted(set(dry_days) - matched_days_this_hour)
    missing_wet = sorted(set(wet_days) - matched_days_this_hour)
    if missing_dry:
        print(f"    [info] {len(missing_dry)} dry-preferred day(s) missing at {hr} LST: "
              f"{missing_dry[:15]}{' ...' if len(missing_dry) > 15 else ''}")
    if missing_wet:
        print(f"    [info] {len(missing_wet)} wet-preferred day(s) missing at {hr} LST: "
              f"{missing_wet[:15]}{' ...' if len(missing_wet) > 15 else ''}")
    z_dry = ds_hr["z"].isel(time=np.where(dry_mask)[0]).mean(dim="time").values.copy()
    z_wet = ds_hr["z"].isel(time=np.where(wet_mask)[0]).mean(dim="time").values.copy()
    z_dry[below_ground_mask] = np.nan
    z_wet[below_ground_mask] = np.nan
    composites[hr] = {
        "dry": (z_dry, n_dry_matched),
        "wet": (z_wet, n_wet_matched),
    }
# ----------------------------------------------------------------------
# CACHE -- save the composite arrays (plain numpy) so a paired plotting
# cell can reload and re-plot without repeating the slow multi-file load
# above.
# ----------------------------------------------------------------------
cache_data = {
    "hours": HOURS,
    "threshold": THRESHOLD,
    "n_dry_days": len(dry_days),
    "n_wet_days": len(wet_days),
    "lons": lons,
    "lats": lats,
    "level_850_pa": LEVEL_850_PA,
    "composites": {
        hr: {cat: {"z": composites[hr][cat][0], "n_matched": composites[hr][cat][1]} for cat in ("dry", "wet")}
        for hr in HOURS
    },
}
cache_path = os.path.join(OUT_DIR, "z850_composite_new_master_20gridpt_all_hours_cache.pkl")
with open(cache_path, "wb") as f:
    pickle.dump(cache_data, f)
print(f"Saved composite cache: {cache_path}")
print("Done.")