import os
import glob
import pickle
import numpy as np
import pandas as pd
import xarray as xr

# ======================================================================
# SECOND REVISION: 850 hPa wind composites at 0 LST for dry- vs.
# wet-preferred days, using PERCENTILE-BASED thresholds on the REGIONAL
# (5x5 neighborhood, >=70% same coupling regime) classification.
#
# Preferred-day definition (computed separately for each regime):
#   dry base set = days with >=1 regional dry APE and 0 regional wet APEs
#   dry-preferred day = day in the dry base set whose daily count of
#                       regional dry APE grid points is > the p-th
#                       percentile of that base set's counts
#   (wet: same, with dry/wet swapped)
#
# Percentiles tested: 50 (median) and 75. Thresholds are computed from the
# data and printed; expected values from the exploratory check:
#   p50: dry > 44, wet > 12      p75: dry > 98, wet > 37
#
# One cache per percentile, each in the same format as the existing wind
# caches (plus threshold_dry / threshold_wet / percentile), 0 LST only.
# Terrain-masked exactly as in the original wind script (850 hPa below the
# local surface -> NaN, SGP sub-domain only).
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

CACHE_PATHS = {p: os.path.join(OUT_DIR, f"wind850_0lst_regional5x5_70_p{p}_cache.pkl") for p in PERCENTILES}

for path in CACHE_PATHS.values():
    if os.path.exists(path):
        raise FileExistsError(f"{path} already exists -- rename or delete it first.")

# ----------------------------------------------------------------------
# STEP 1: daily regional APE counts and percentile-based preferred days.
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

# ----------------------------------------------------------------------
# STEP 1b: per-gridpoint average_sp -> 850 hPa below-ground mask.
# ----------------------------------------------------------------------
avg_sp_grid = master.groupby(["latitude", "longitude"], as_index=False)["average_sp"].mean()
del master, daily

# ----------------------------------------------------------------------
# STEP 2: load 850 hPa winds at 0 LST only (same sources/merge logic as
# the original wind script).
# ----------------------------------------------------------------------
base_path = "/data/rong4/Data/ERA5/3hourly/quvw_US"
years_old = [str(y) for y in range(1979, 2023)]
new_uv_dir = os.path.expanduser("~/data/era5sgp/era5_ml_u_and_v_full_us_2022_2025")


def get_files_yizhou(folder, component):
    files = glob.glob(os.path.join(base_path, folder, f"era5.{component}.*.nc"))
    return [f for f in files if any(y in os.path.basename(f) for y in years_old)]


def standardize_uv_dataset(ds):
    rename_map = {}
    if "valid_time" in ds.coords or "valid_time" in ds.dims:
        rename_map["valid_time"] = "time"
    if "pressure_level" in ds.coords or "pressure_level" in ds.dims:
        rename_map["pressure_level"] = "level"
    if rename_map:
        ds = ds.rename(rename_map)
    ds = ds[[v for v in ["u", "v"] if v in ds.data_vars]]
    return ds.drop_vars("expver", errors="ignore")


def prep(ds, year_start, year_stop):
    ds = standardize_uv_dataset(ds)
    ds["time"] = ds["time"] - pd.Timedelta(hours=6)
    ds = ds.sel(level=850)
    ds = ds.sel(time=ds.time.dt.hour == HOUR)
    ds = ds.where(
        (ds.time.dt.month.isin(WARM_MONTHS)) & (ds.time.dt.year >= year_start) & (ds.time.dt.year <= year_stop),
        drop=True,
    )
    return ds


print("Loading 1979-2022 winds...")
u_files_old = get_files_yizhou("u_component_of_wind", "u_component_of_wind")
v_files_old = get_files_yizhou("v_component_of_wind", "v_component_of_wind")
uv_old = prep(xr.open_mfdataset(u_files_old + v_files_old, combine="by_coords", chunks={"time": 24}), 1979, 2022)

print("Loading 2022-2025 winds...")
new_files = sorted(glob.glob(os.path.join(new_uv_dir, "*.nc")))
if not new_files:
    raise FileNotFoundError(f"No .nc files found in {new_uv_dir}")
uv_new = prep(xr.open_mfdataset(new_files, combine="by_coords", chunks={"time": 24}), 2022, 2025)

print("Combining and loading 0 LST into memory...")
winds = xr.concat([uv_old, uv_new], dim="time", join="exact").sortby("time")
t = pd.Index(winds.time.values)
dupes = t.duplicated(keep="first")
if dupes.any():
    winds = winds.isel(time=~xr.DataArray(dupes, dims="time"))
winds = winds.load()

lons = winds["longitude"].values
lats = winds["latitude"].values
day_index = pd.DatetimeIndex(winds.time.values).normalize()
print(f"  {len(day_index):,} days at {HOUR} LST")

# below-ground mask on the wind grid (nearest-neighbor snap)
below_ground_mask = np.zeros((len(lats), len(lons)), dtype=bool)
for _, row in avg_sp_grid.iterrows():
    if row["average_sp"] < LEVEL_850_PA:
        i = int(np.argmin(np.abs(lats - row["latitude"])))
        j = int(np.argmin(np.abs(lons - row["longitude"])))
        below_ground_mask[i, j] = True
print(f"  [check] {below_ground_mask.sum()} wind-grid cells masked (850 hPa below ground)")

# ----------------------------------------------------------------------
# STEP 3: composites per percentile, save one cache each.
# ----------------------------------------------------------------------
for p, v in variants.items():
    out = {}
    for cat, days in [("dry", v["dry_days"]), ("wet", v["wet_days"])]:
        mask = day_index.isin(days)
        n_matched = int(mask.sum())
        u = winds["u"].isel(time=np.where(mask)[0]).mean(dim="time").values.copy()
        vv = winds["v"].isel(time=np.where(mask)[0]).mean(dim="time").values.copy()
        u[below_ground_mask] = np.nan
        vv[below_ground_mask] = np.nan
        out[cat] = {"u": u, "v": vv, "wind_speed": np.sqrt(u ** 2 + vv ** 2), "n_matched": n_matched}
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
        "terrain_masked": True,
        "level_850_pa": LEVEL_850_PA,
        "composites": {HOUR: out},
    }
    with open(CACHE_PATHS[p], "wb") as f:
        pickle.dump(cache, f)
    print(f"Saved: {CACHE_PATHS[p]}")

print("Done.")