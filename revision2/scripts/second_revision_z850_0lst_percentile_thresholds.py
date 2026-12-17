import os
import glob
import pickle
import numpy as np
import pandas as pd
import xarray as xr

# ======================================================================
# SECOND REVISION: 850 hPa geopotential height composites at 0 LST for
# dry- vs. wet-preferred days, using PERCENTILE-BASED thresholds on the
# REGIONAL (5x5 neighborhood, >=70% same coupling regime) classification.
# Supplementary figure (replaces the old 20-grid-point z850 figure).
#
# Preferred-day definition (identical to the wind850 / z500 scripts):
#   dry base set = days with >=1 dry APE and 0 wet APEs
#   dry-preferred day = day in the dry base set whose daily dry APE count
#                       is > the p-th percentile of that base set's counts
#   (wet: same, with dry/wet swapped)
#   Expected: p50 dry > 44 (1,830 days), wet > 12 (304 days)
#
# Data: single archive ~/data/era5sgp/era5_sl_850_geopotential_full_us
# (no OLD+NEW merge), as in compute_z850_composite_new_master_all_hours.py.
# Terrain mask: SGP grid points with mean surface pressure < 850 hPa.
#
# Never overwrites: stops if any of its output files already exist.
# ======================================================================

HOME = os.path.expanduser("~")
MASTER_PATH = os.path.join(HOME, "master_w_sp_1979_2025_revised_smi_ape_zero_precip_regional5x5_70.pkl")
OUT_DIR = os.path.join(HOME, "sensitivity_analyses", "synoptic_percentile_thresholds_regional5x5_70")
os.makedirs(OUT_DIR, exist_ok=True)

PERCENTILES = [50, 75]
HOUR = 0
WARM_MONTHS = [5, 6, 7, 8, 9]
LEVEL_850_PA = 85000.0
START_YEAR, END_YEAR = 1979, 2025
G = 9.81

GEOPATH_850 = os.path.expanduser("~/data/era5sgp/era5_sl_850_geopotential_full_us")
LAT_SLICE = slice(50, 25)
LON_SLICE_180 = slice(-125, -65)

CACHE_PATHS = {p: os.path.join(OUT_DIR, f"z850_0lst_regional5x5_70_p{p}_cache.pkl") for p in PERCENTILES}

for path in CACHE_PATHS.values():
    if os.path.exists(path):
        raise FileExistsError(f"{path} already exists -- rename or delete it first.")

# ----------------------------------------------------------------------
# STEP 1: daily regional APE counts and percentile-based preferred days
# ----------------------------------------------------------------------
print(f"Loading master: {MASTER_PATH}")
master = pd.read_pickle(MASTER_PATH)
master["date"] = pd.to_datetime(master["date"])

n_dry = int(master["dryape"].sum())
n_wet = int(master["wetape"].sum())
print(f"  dryape count: {n_dry:,}  |  wetape count: {n_wet:,}")
print(f"  [check] expected (regional 5x5, 70%): 353,544 dry / 65,652 wet -- "
      + ("OK" if (n_dry == 353544 and n_wet == 65652) else "[WARNING] mismatch -- double check MASTER_PATH"))

daily = master.groupby(master["date"].dt.normalize())[["dryape", "wetape"]].sum()


def preferred_days(daily, p):
    dry_base = daily.loc[(daily["dryape"] > 0) & (daily["wetape"] == 0), "dryape"]
    wet_base = daily.loc[(daily["wetape"] > 0) & (daily["dryape"] == 0), "wetape"]
    thr_dry = float(np.percentile(dry_base, p))
    thr_wet = float(np.percentile(wet_base, p))
    dry_days = pd.DatetimeIndex(dry_base.index[dry_base > thr_dry])
    wet_days = pd.DatetimeIndex(wet_base.index[wet_base > thr_wet])
    return thr_dry, thr_wet, dry_days, wet_days, len(dry_base), len(wet_base)


variants = {}
for p in PERCENTILES:
    thr_dry, thr_wet, dry_days, wet_days, n_dry_base, n_wet_base = preferred_days(daily, p)
    variants[p] = {"thr_dry": thr_dry, "thr_wet": thr_wet, "dry_days": dry_days, "wet_days": wet_days}
    print(f"  p{p}: dry > {thr_dry:.0f} -> {len(dry_days):,} of {n_dry_base:,} dry-only days | "
          f"wet > {thr_wet:.0f} -> {len(wet_days):,} of {n_wet_base:,} wet-only days")

avg_sp_grid = master.groupby(["latitude", "longitude"], as_index=False)["average_sp"].mean()
print(f"  [check] {int((avg_sp_grid['average_sp'] < LEVEL_850_PA).sum())}/{len(avg_sp_grid)} SGP grid points "
      f"have average_sp < 850 hPa (expected 109/1517)")
del master, daily

# ----------------------------------------------------------------------
# STEP 2: load 850 hPa geopotential height (single archive)
# ----------------------------------------------------------------------
def standardize_time_level(ds):
    rename_map = {}
    if "valid_time" in ds.coords or "valid_time" in ds.dims:
        rename_map["valid_time"] = "time"
    if "pressure_level" in ds.coords or "pressure_level" in ds.dims:
        rename_map["pressure_level"] = "level"
    return ds.rename(rename_map) if rename_map else ds


def ensure_lon_convention(ds):
    if float(ds.longitude.max()) > 180:
        ds = ds.assign_coords(longitude=(((ds.longitude + 180) % 360) - 180)).sortby("longitude")
    return ds


print(f"Loading 850 hPa geopotential from: {GEOPATH_850}")
z850_files = sorted(glob.glob(os.path.join(GEOPATH_850, "*.nc")))
if not z850_files:
    raise FileNotFoundError(f"No .nc files found in: {GEOPATH_850}")

z850 = standardize_time_level(xr.open_mfdataset(z850_files, combine="by_coords", chunks={"valid_time": 24}))
if "level" in z850.coords:
    available_levels = sorted(np.atleast_1d(z850["level"].values).tolist())
    if 850 not in available_levels:
        raise ValueError(f"850 hPa not found in this archive's levels ({available_levels}).")
    z850 = z850.sel(level=850)
z850 = z850.drop_vars("expver", errors="ignore")
if "expver" in z850.coords:
    z850 = z850.reset_coords("expver", drop=True)

z850 = ensure_lon_convention(z850)
z850 = z850.sel(latitude=LAT_SLICE, longitude=LON_SLICE_180)
z850["time"] = z850["time"] - pd.Timedelta(hours=6)
if "z" not in z850.data_vars:
    raise KeyError(f"Expected variable 'z' not found. Vars: {list(z850.data_vars)}")
z850["z"] = z850["z"] / G
z850 = z850.sel(time=z850.time.dt.hour == HOUR)
z850 = z850.where(
    (z850.time.dt.month.isin(WARM_MONTHS)) & (z850.time.dt.year >= START_YEAR) & (z850.time.dt.year <= END_YEAR),
    drop=True,
)

print("Loading 0 LST into memory...")
z850 = z850.load()
t_index = pd.Index(z850.time.values)
dupes = t_index.duplicated(keep="first")
if dupes.any():
    print(f"  dropping {int(dupes.sum())} duplicate timestamps")
    z850 = z850.isel(time=~xr.DataArray(dupes, dims="time"))

actual_start, actual_end = pd.Timestamp(z850.time.min().values), pd.Timestamp(z850.time.max().values)
print(f"  time range covered: {actual_start} to {actual_end}")
if actual_end.year < END_YEAR:
    print(f"  [WARNING] archive stops at {actual_end.year}, short of {END_YEAR}.")

lons = z850["longitude"].values
lats = z850["latitude"].values
day_index = pd.DatetimeIndex(z850.time.values).normalize()

below_ground_mask = np.zeros((len(lats), len(lons)), dtype=bool)
for _, row in avg_sp_grid.iterrows():
    if row["average_sp"] < LEVEL_850_PA:
        i = int(np.argmin(np.abs(lats - row["latitude"])))
        j = int(np.argmin(np.abs(lons - row["longitude"])))
        below_ground_mask[i, j] = True
print(f"  [check] {below_ground_mask.sum()} z850-grid cells masked below ground")

# ----------------------------------------------------------------------
# STEP 3: composites per percentile, save one cache each
# ----------------------------------------------------------------------
for p, v in variants.items():
    out = {}
    for cat, days in [("dry", v["dry_days"]), ("wet", v["wet_days"])]:
        mask = day_index.isin(days)
        n_matched = int(mask.sum())
        z = z850["z"].isel(time=np.where(mask)[0]).mean(dim="time").values.copy()
        z[below_ground_mask] = np.nan
        out[cat] = {"z": z, "n_matched": n_matched}
        print(f"  p{p} {cat}: matched {n_matched:,}/{len(days):,} preferred days at {HOUR} LST")

    cache = {
        "hours": [HOUR],
        "percentile": p,
        "threshold_dry": v["thr_dry"],
        "threshold_wet": v["thr_wet"],
        "threshold": f"p{p}",
        "n_dry_days": len(v["dry_days"]),
        "n_wet_days": len(v["wet_days"]),
        "lons": lons,
        "lats": lats,
        "level_850_pa": LEVEL_850_PA,
        "composites": {HOUR: out},
    }
    with open(CACHE_PATHS[p], "wb") as f:
        pickle.dump(cache, f)
    print(f"Saved: {CACHE_PATHS[p]}")

print("Done.")