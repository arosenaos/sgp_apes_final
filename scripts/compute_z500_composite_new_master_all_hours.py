import os
import glob
import pickle
import numpy as np
import pandas as pd
import xarray as xr

# ======================================================================
# 500 hPa geopotential height composite on the NEW master
# (master_w_sp_1979_2025_revised_smi_ape_zero_precip.pkl), using the SAME
# day-level regime classification as the wind composite script
# (plot_850hpa_winds_new_master_all_hours_terrain_masked.py): a day is
# "dry-preferred" if >20 dry APEs occurred domain-wide and 0 wet APEs did
# (vice versa for wet-preferred).
#
# Recreates the originally submitted Figure 7 ("Composite 500 hPa
# geopotential height for dry vs. wet APE preferred regimes", 0 LST only,
# era5_geopotential.ipynb) but EXTENDED to all 8 three-hourly LST slots
# (0,3,6,9,12,15,18,21), matching the wind figure's format: one row per
# hour, dry/wet side by side, one shared colorbar per row -- except here
# each panel is a filled contour of geopotential height (meters) rather
# than a wind quiver.
#
# DATA-SOURCE VALIDATION vs. the original notebook: the original merged
# an OLD archive (/data/rong4/.../ERA5_1deg/geopotential, 1979-2024) with
# a NEW archive (era5_sl_500_geopotential_full_us_2024_and_2025) that it
# explicitly converts to -180/180 convention -- but never converts the
# OLD side to match. Rather than assume that asymmetry was a bug (it may
# well have been deliberate -- e.g. if the OLD archive's native grid
# genuinely differs from NEW's in more than just labeling), this script
# does NOT silently "fix" it. Instead it:
#   1) prints each archive's native longitude/latitude range AND grid
#      spacing BEFORE touching either, so the actual conventions/
#      resolutions are visible rather than assumed (OLD is literally
#      named "ERA5_1deg" -- 1-degree regridded -- while NEW's naming
#      doesn't suggest any regridding, so a RESOLUTION mismatch is at
#      least as plausible a concern as a pure labeling mismatch);
#   2) normalizes longitude convention on both sides (a no-op wherever a
#      side is already in -180/180 -- this alone does not force any
#      change if the original asymmetric handling was actually fine);
#   3) explicitly checks whether the two grids are IDENTICAL after that
#      normalization; only if they are NOT does it regrid OLD onto NEW's
#      native grid (linear interpolation) before merging -- rather than
#      relying on xr.concat's label-based join to happen to work out;
#   4) after merging, spot-checks that a sample OLD-era timestamp and a
#      sample NEW-era timestamp both have real (non-NaN) data across the
#      shared grid, as a direct empirical confirmation the merge worked,
#      instead of just trusting the grid-comparison logic above.
# Read the printed diagnostics when you run this -- they'll show exactly
# what each archive's native grid looks like and whether regridding
# actually fired.
#
# Terrain masking: included for consistency with every other composite
# in this project (average_sp-based, SGP sub-domain only), but 500 hPa
# (~5500 m) sits far above any Great Plains terrain, so this is expected
# to mask ~0 gridpoints -- included defensively rather than assumed.
# ======================================================================

HOME = os.path.expanduser("~")
MASTER_PATH = os.path.join(HOME, "master_w_sp_1979_2025_revised_smi_ape_zero_precip.pkl")
OUT_DIR = os.path.join(HOME, "sensitivity_analyses", "new_master_z500_check")
os.makedirs(OUT_DIR, exist_ok=True)

WARM_MONTHS = [5, 6, 7, 8, 9]
THRESHOLD = 20  # old fixed grid-point threshold
HOURS = [0, 3, 6, 9, 12, 15, 18, 21]
LEVEL_500_PA = 50000.0
START_YEAR, END_YEAR = 1979, 2025
G = 9.81

SGP_LON_MIN, SGP_LON_MAX = -105, -95
SGP_LAT_MIN, SGP_LAT_MAX = 30, 39

GEOPATH_OLD = "/data/rong4/yzhuang/Data/ERA5_1deg/geopotential"
GEOPATH_NEW = os.path.expanduser("~/data/era5sgp/era5_sl_500_geopotential_full_us_2024_and_2025")
LAT_SLICE = slice(50, 25)
LON_SLICE_180 = slice(-125, -65)  # both old and new converted to this convention

# ----------------------------------------------------------------------
# STEP 1: classify dry-preferred / wet-preferred days -- IDENTICAL logic
# to plot_850hpa_winds_new_master_all_hours_terrain_masked.py.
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
# STEP 1b: per-gridpoint average_sp (SGP sub-domain only) -> below-500hPa
# mask, same convention as the wind script.
# ----------------------------------------------------------------------
if "average_sp" not in master.columns:
    raise ValueError("master is missing 'average_sp' -- cannot terrain-mask. Aborting.")
avg_sp_grid = master.groupby(["latitude", "longitude"], as_index=False)["average_sp"].mean()
n_below_ground = int((avg_sp_grid["average_sp"] < LEVEL_500_PA).sum())
print(f"  [check] {n_below_ground}/{len(avg_sp_grid)} SGP-domain gridpoints have average_sp < "
      f"{LEVEL_500_PA:.0f} Pa (500 hPa below ground) -- expected ~0 given typical SGP elevation")

# ----------------------------------------------------------------------
# STEP 2: load 500 hPa geopotential height, OLD (1979-2024) + NEW
# (2024-2025), with explicit grid diagnostics and validated (not
# assumed) reconciliation -- see docstring above.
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


def year_month_from_old_filename(path):
    name = os.path.basename(path)
    ym = name.split(".")[2]
    return int(ym[:4]), int(ym[4:6])


print("Loading OLD (1979-2024) 500 hPa geopotential files...")
geofiles_old_all = sorted(glob.glob(os.path.join(GEOPATH_OLD, "*.nc")))
geofiles_old = [
    f for f in geofiles_old_all
    if (lambda ym: ym[1] in WARM_MONTHS and START_YEAR <= ym[0] <= min(END_YEAR, 2024))(year_month_from_old_filename(f))
]
if not geofiles_old:
    raise FileNotFoundError("No OLD geopotential files matched the year range.")
z500_old = xr.open_mfdataset(geofiles_old, combine="by_coords", chunks={"time": 24})
z500_old = standardize_time_level(z500_old)
if "level" in z500_old.coords:
    z500_old = z500_old.sel(level=500)
z500_old = z500_old.drop_vars("expver", errors="ignore")
if "expver" in z500_old.coords:
    z500_old = z500_old.reset_coords("expver", drop=True)

print("Loading NEW (2024-2025) 500 hPa geopotential files...")
geofiles_new = sorted(glob.glob(os.path.join(GEOPATH_NEW, "*.nc")))
if not geofiles_new:
    raise FileNotFoundError(f"No .nc files found in: {GEOPATH_NEW}")
z500_new = xr.open_mfdataset(geofiles_new, combine="by_coords", chunks={"valid_time": 24})
z500_new = standardize_time_level(z500_new)
if "level" in z500_new.coords:
    z500_new = z500_new.sel(level=500)
z500_new = z500_new.drop_vars("expver", errors="ignore")
if "expver" in z500_new.coords:
    z500_new = z500_new.reset_coords("expver", drop=True)

print("\n[grid diagnostic] native grids, BEFORE any convention/resolution reconciliation:")
print_grid_info("OLD", z500_old)
print_grid_info("NEW", z500_new)

# Normalize longitude convention -- a no-op on whichever side is already
# in -180/180, so this by itself does not force a change unless a side
# actually is in 0-360.
z500_old = ensure_lon_convention(z500_old)
z500_new = ensure_lon_convention(z500_new)

print("\n[grid diagnostic] grids AFTER longitude-convention normalization (before any regridding):")
print_grid_info("OLD", z500_old)
print_grid_info("NEW", z500_new)

lats_match = np.array_equal(np.sort(z500_old.latitude.values), np.sort(z500_new.latitude.values))
lons_match = np.array_equal(np.sort(z500_old.longitude.values), np.sort(z500_new.longitude.values))
print(f"\n[grid diagnostic] OLD and NEW grids identical after convention normalization? "
      f"latitude match={lats_match}, longitude match={lons_match}")

if lats_match and lons_match:
    print("  -> grids already identical -- concatenating directly, no regridding needed.")
else:
    print("  -> grids differ (convention and/or resolution) -- regridding OLD onto NEW's native "
          "grid via linear interpolation before merging, rather than relying on a label-matched "
          "concat to happen to work.")
    z500_old = z500_old.interp(latitude=z500_new["latitude"], longitude=z500_new["longitude"], method="linear")

# Shared lat/lon window + LST shift + unit conversion, applied identically
# to both sides now that they're on the same grid.
def finalize(ds):
    ds = ds.sel(latitude=LAT_SLICE, longitude=LON_SLICE_180)
    ds["time"] = ds["time"] - pd.Timedelta(hours=6)
    if "z" not in ds.data_vars:
        raise KeyError(f"Expected variable 'z' not found. Vars: {list(ds.data_vars)}")
    ds["z"] = ds["z"] / G
    return ds


z500_old = finalize(z500_old)
z500_old = z500_old.where(
    (z500_old.time.dt.month.isin(WARM_MONTHS)) &
    (z500_old.time.dt.year >= START_YEAR) & (z500_old.time.dt.year <= END_YEAR),
    drop=True,
)

z500_new = finalize(z500_new)
z500_new = z500_new.where(
    (z500_new.time.dt.month.isin(WARM_MONTHS)) &
    (z500_new.time.dt.year >= START_YEAR) & (z500_new.time.dt.year <= END_YEAR),
    drop=True,
)

print("\nCombining OLD + NEW, deduping overlap...")
z500 = xr.concat([z500_old, z500_new], dim="time", join="exact").sortby("time")
t_index = pd.Index(z500.time.values)
dupes = t_index.duplicated(keep="first")
if dupes.any():
    print(f"  dropping {int(dupes.sum())} duplicate timestamps (kept OLD copy where overlapping)")
    z500 = z500.isel(time=~xr.DataArray(dupes, dims="time"))

print("Loading into memory...")
z500 = z500.load()
print(f"  time range: {pd.Timestamp(z500.time.min().values)} to {pd.Timestamp(z500.time.max().values)}")
print(f"  final grid size: n_lon={z500.sizes['longitude']}, n_lat={z500.sizes['latitude']} "
      f"(should NOT be roughly double either source's count -- that would mean the merge still "
      f"produced a mismatched/doubled axis)")

# ----------------------------------------------------------------------
# STEP 2c: post-merge empirical sanity check -- confirm a sample OLD-era
# timestamp AND a sample NEW-era timestamp both have real (non-NaN) data
# across the shared grid. This is the direct test of whether the merge
# actually worked, rather than trusting the grid-comparison logic above.
# ----------------------------------------------------------------------
old_year_times = z500["time"].where(z500["time"].dt.year < 2024, drop=True)
new_year_times = z500["time"].where(z500["time"].dt.year >= 2024, drop=True)
if old_year_times.size > 0:
    sample_old = z500["z"].sel(time=old_year_times.values[0])
    frac_valid_old = float(sample_old.notnull().mean())
    print(f"  [check] sample OLD-era timestamp ({pd.Timestamp(old_year_times.values[0])}): "
          f"{frac_valid_old:.1%} of grid cells non-NaN (expect ~100%)")
else:
    print("  [WARNING] no OLD-era (pre-2024) timestamps found in the merged dataset.")
if new_year_times.size > 0:
    sample_new = z500["z"].sel(time=new_year_times.values[0])
    frac_valid_new = float(sample_new.notnull().mean())
    print(f"  [check] sample NEW-era timestamp ({pd.Timestamp(new_year_times.values[0])}): "
          f"{frac_valid_new:.1%} of grid cells non-NaN (expect ~100%)")
else:
    print("  [WARNING] no NEW-era (2024+) timestamps found in the merged dataset.")

lons = z500["longitude"].values
lats = z500["latitude"].values

# ----------------------------------------------------------------------
# STEP 2b: below-ground mask on the z500 grid (nearest-neighbor snap
# from the SGP-domain average_sp grid), same pattern as the wind script.
# ----------------------------------------------------------------------
def nearest_idx(arr, val):
    return int(np.argmin(np.abs(arr - val)))


below_ground_mask = np.zeros((len(lats), len(lons)), dtype=bool)
for _, row in avg_sp_grid.iterrows():
    if row["average_sp"] < LEVEL_500_PA:
        i = nearest_idx(lats, row["latitude"])
        j = nearest_idx(lons, row["longitude"])
        below_ground_mask[i, j] = True
print(f"  [check] {below_ground_mask.sum()} z500-grid cells marked below-ground")

# ----------------------------------------------------------------------
# STEP 3: per-hour dry/wet composite, matched by calendar day (same
# matching convention as the wind script).
# ----------------------------------------------------------------------
composites = {}
for hr in HOURS:
    print(f"Selecting/compositing hour {hr} LST...")
    ds_hr = z500.sel(time=z500.time.dt.hour == hr)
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
# CACHE -- save the composite arrays (plain numpy) so the paired plotting
# cell can reload and re-plot without repeating the slow decades-of-files
# load above.
# ----------------------------------------------------------------------
cache_data = {
    "hours": HOURS,
    "threshold": THRESHOLD,
    "n_dry_days": len(dry_days),
    "n_wet_days": len(wet_days),
    "lons": lons,
    "lats": lats,
    "level_500_pa": LEVEL_500_PA,
    "composites": {
        hr: {cat: {"z": composites[hr][cat][0], "n_matched": composites[hr][cat][1]} for cat in ("dry", "wet")}
        for hr in HOURS
    },
}
cache_path = os.path.join(OUT_DIR, "z500_composite_new_master_20gridpt_all_hours_cache.pkl")
with open(cache_path, "wb") as f:
    pickle.dump(cache_data, f)
print(f"Saved composite cache: {cache_path}")
print("Done.")