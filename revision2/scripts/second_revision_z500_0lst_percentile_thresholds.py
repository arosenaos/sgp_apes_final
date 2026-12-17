import os
import glob
import pickle
import numpy as np
import pandas as pd
import xarray as xr

# ======================================================================
# SECOND REVISION: 500 hPa geopotential height composites at 0 LST for
# dry- vs. wet-preferred days, using PERCENTILE-BASED thresholds on the
# REGIONAL (5x5 neighborhood, >=70% same coupling regime) classification.
#
# Preferred-day definition (computed separately for each regime):
#   dry base set = days with >=1 regional dry APE and 0 regional wet APEs
#   dry-preferred day = day in the dry base set whose daily count of
#                       regional dry APE grid points is > the p-th
#                       percentile of that base set's counts
#   (wet: same, with dry/wet swapped)
#
# Percentiles tested: 50 (median) and 75. Expected thresholds:
#   p50: dry > 44, wet > 12      p75: dry > 98, wet > 37
#
# Data handling (OLD 1979-2024 + NEW 2024-2025 archives, grid diagnostics,
# regridding only if grids differ, post-merge sanity check) is unchanged
# from compute_z500_composite_new_master_all_hours.py; only 0 LST is
# kept. One cache per percentile, same format as the existing z500 cache
# (plus threshold_dry / threshold_wet / percentile).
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
LEVEL_500_PA = 50000.0
START_YEAR, END_YEAR = 1979, 2025
G = 9.81

GEOPATH_OLD = "/data/rong4/yzhuang/Data/ERA5_1deg/geopotential"
GEOPATH_NEW = os.path.expanduser("~/data/era5sgp/era5_sl_500_geopotential_full_us_2024_and_2025")
LAT_SLICE = slice(50, 25)
LON_SLICE_180 = slice(-125, -65)

CACHE_PATHS = {p: os.path.join(OUT_DIR, f"z500_0lst_regional5x5_70_p{p}_cache.pkl") for p in PERCENTILES}

for path in CACHE_PATHS.values():
    if os.path.exists(path):
        raise FileExistsError(f"{path} already exists -- rename or delete it first.")

# ----------------------------------------------------------------------
# STEP 1: daily regional APE counts and percentile-based preferred days
# (identical to the wind script).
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
del master, daily

# ----------------------------------------------------------------------
# STEP 2: load 500 hPa geopotential height (unchanged data handling).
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
    ym = os.path.basename(path).split(".")[2]
    return int(ym[:4]), int(ym[4:6])


def drop_expver(ds):
    ds = ds.drop_vars("expver", errors="ignore")
    if "expver" in ds.coords:
        ds = ds.reset_coords("expver", drop=True)
    return ds


print("Loading OLD (1979-2024) 500 hPa geopotential files...")
geofiles_old = [
    f for f in sorted(glob.glob(os.path.join(GEOPATH_OLD, "*.nc")))
    if (lambda ym: ym[1] in WARM_MONTHS and START_YEAR <= ym[0] <= min(END_YEAR, 2024))(year_month_from_old_filename(f))
]
if not geofiles_old:
    raise FileNotFoundError("No OLD geopotential files matched the year range.")
z500_old = standardize_time_level(xr.open_mfdataset(geofiles_old, combine="by_coords", chunks={"time": 24}))
if "level" in z500_old.coords:
    z500_old = z500_old.sel(level=500)
z500_old = drop_expver(z500_old)

print("Loading NEW (2024-2025) 500 hPa geopotential files...")
geofiles_new = sorted(glob.glob(os.path.join(GEOPATH_NEW, "*.nc")))
if not geofiles_new:
    raise FileNotFoundError(f"No .nc files found in: {GEOPATH_NEW}")
z500_new = standardize_time_level(xr.open_mfdataset(geofiles_new, combine="by_coords", chunks={"valid_time": 24}))
if "level" in z500_new.coords:
    z500_new = z500_new.sel(level=500)
z500_new = drop_expver(z500_new)

print("\n[grid diagnostic] native grids:")
print_grid_info("OLD", z500_old)
print_grid_info("NEW", z500_new)

z500_old = ensure_lon_convention(z500_old)
z500_new = ensure_lon_convention(z500_new)

lats_match = np.array_equal(np.sort(z500_old.latitude.values), np.sort(z500_new.latitude.values))
lons_match = np.array_equal(np.sort(z500_old.longitude.values), np.sort(z500_new.longitude.values))
print(f"[grid diagnostic] grids identical after convention normalization? lat={lats_match}, lon={lons_match}")
if not (lats_match and lons_match):
    print("  -> regridding OLD onto NEW's grid (linear) before merging.")
    z500_old = z500_old.interp(latitude=z500_new["latitude"], longitude=z500_new["longitude"], method="linear")


def finalize(ds):
    ds = ds.sel(latitude=LAT_SLICE, longitude=LON_SLICE_180)
    ds["time"] = ds["time"] - pd.Timedelta(hours=6)
    if "z" not in ds.data_vars:
        raise KeyError(f"Expected variable 'z' not found. Vars: {list(ds.data_vars)}")
    ds["z"] = ds["z"] / G
    ds = ds.sel(time=ds.time.dt.hour == HOUR)
    ds = ds.where(
        (ds.time.dt.month.isin(WARM_MONTHS)) & (ds.time.dt.year >= START_YEAR) & (ds.time.dt.year <= END_YEAR),
        drop=True,
    )
    return ds


z500_old = finalize(z500_old)
z500_new = finalize(z500_new)

print("\nCombining OLD + NEW, deduping overlap, loading 0 LST into memory...")
z500 = xr.concat([z500_old, z500_new], dim="time", join="exact").sortby("time")
t_index = pd.Index(z500.time.values)
dupes = t_index.duplicated(keep="first")
if dupes.any():
    print(f"  dropping {int(dupes.sum())} duplicate timestamps (kept OLD copy)")
    z500 = z500.isel(time=~xr.DataArray(dupes, dims="time"))
z500 = z500.load()
print(f"  time range: {pd.Timestamp(z500.time.min().values)} to {pd.Timestamp(z500.time.max().values)}")

for label, sel in [("OLD-era", z500["time"].dt.year < 2024), ("NEW-era", z500["time"].dt.year >= 2024)]:
    times = z500["time"].where(sel, drop=True)
    if times.size > 0:
        frac = float(z500["z"].sel(time=times.values[0]).notnull().mean())
        print(f"  [check] sample {label} timestamp ({pd.Timestamp(times.values[0])}): {frac:.1%} non-NaN (expect ~100%)")
    else:
        print(f"  [WARNING] no {label} timestamps found in the merged dataset.")

lons = z500["longitude"].values
lats = z500["latitude"].values
day_index = pd.DatetimeIndex(z500.time.values).normalize()

below_ground_mask = np.zeros((len(lats), len(lons)), dtype=bool)
for _, row in avg_sp_grid.iterrows():
    if row["average_sp"] < LEVEL_500_PA:
        i = int(np.argmin(np.abs(lats - row["latitude"])))
        j = int(np.argmin(np.abs(lons - row["longitude"])))
        below_ground_mask[i, j] = True
print(f"  [check] {below_ground_mask.sum()} z500-grid cells masked (expected ~0)")

# ----------------------------------------------------------------------
# STEP 3: composites per percentile, save one cache each.
# ----------------------------------------------------------------------
for p, v in variants.items():
    out = {}
    for cat, days in [("dry", v["dry_days"]), ("wet", v["wet_days"])]:
        mask = day_index.isin(days)
        n_matched = int(mask.sum())
        z = z500["z"].isel(time=np.where(mask)[0]).mean(dim="time").values.copy()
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
        "level_500_pa": LEVEL_500_PA,
        "composites": {HOUR: out},
    }
    with open(CACHE_PATHS[p], "wb") as f:
        pickle.dump(cache, f)
    print(f"Saved: {CACHE_PATHS[p]}")

print("Done.")