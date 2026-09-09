import os
import glob
import pickle
import numpy as np
import pandas as pd
import xarray as xr

# ======================================================================
# 850 hPa WIND MAP -- REGIME GRID-POINT-THRESHOLD SENSITIVITY (COMPUTE ONLY)
#
# Different axis than the SMI-threshold sensitivity test
# (wind850_smi_threshold_sensitivity_comparison.py, which held the >20
# grid-point rule fixed and varied the SMI dry/wet split). This script
# holds the SMI split fixed at production's layer1+2, 0.30/0.70 (i.e.
# just reads dryape/wetape straight off the production master, already
# precip-screened -- no re-derivation needed) and instead varies the
# domain-wide GRID-POINT THRESHOLD itself: a day is "dry-preferred" if
# MORE than N grid points are flagged dryape=True and ZERO are flagged
# wetape=True (vice versa for wet), for N = the historical fixed value
# (20 grid points) and N = several percentages of total domain size.
#
# Same PCT_THRESHOLDS list as the original regime_threshold_sensitivity.py
# sweep ([0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 7.5, 10.0] % of domain), reused
# here per Annie's request ("as we did before"), but this time:
#   (a) run on the CURRENT production master (with the 0-6 LST zero-
#       precip screen baked in -- master_w_sp_1979_2025_revised_smi_ape_
#       zero_precip.pkl), not the pre-precip-screen master the original
#       sweep used;
#   (b) actually recreates the 850 hPa wind composite MAP for each
#       threshold (0 LST only, matching the finalized Figure 4), not just
#       a day-count sensitivity curve.
#
# Wind netCDF data (decades of files) loaded ONCE and reused across every
# threshold -- only the classify() step (cheap) differs per threshold.
# ======================================================================

HOME = os.path.expanduser("~")
MASTER_PATH = os.path.join(HOME, "master_w_sp_1979_2025_revised_smi_ape_zero_precip.pkl")
OUT_DIR = os.path.join(HOME, "sensitivity_analyses", "regime_threshold_wind850_comparison")
os.makedirs(OUT_DIR, exist_ok=True)

WARM_MONTHS = [5, 6, 7, 8, 9]
LEVEL_850_PA = 85000.0
HOUR = 0  # 0 LST only -- matches the finalized Figure 4

PCT_THRESHOLDS = [0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 7.5, 10.0]  # same list as regime_threshold_sensitivity.py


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


def load_winds_850_full():
    base_path = "/data/rong4/Data/ERA5/3hourly/quvw_US"
    years_old = [str(y) for y in range(1979, 2023)]
    new_uv_dir = os.path.expanduser("~/data/era5sgp/era5_ml_u_and_v_full_us_2022_2025")

    def get_files_yizhou(folder, component):
        files = glob.glob(os.path.join(base_path, folder, f"era5.{component}.*.nc"))
        return [f for f in files if any(y in os.path.basename(f) for y in years_old)]

    def list_nc_files(path):
        return sorted(glob.glob(os.path.join(os.path.expanduser(path), "*.nc")))

    def standardize_uv_dataset(ds):
        rename_map = {}
        if "valid_time" in ds.coords or "valid_time" in ds.dims:
            rename_map["valid_time"] = "time"
        if "pressure_level" in ds.coords or "pressure_level" in ds.dims:
            rename_map["pressure_level"] = "level"
        if rename_map:
            ds = ds.rename(rename_map)
        keep_vars = [v for v in ["u", "v"] if v in ds.data_vars]
        ds = ds[keep_vars]
        return ds.drop_vars("expver", errors="ignore")

    print("  Loading 1979-2022 winds...")
    u_files_old = get_files_yizhou("u_component_of_wind", "u_component_of_wind")
    v_files_old = get_files_yizhou("v_component_of_wind", "v_component_of_wind")
    uv_old = xr.open_mfdataset(u_files_old + v_files_old, combine="by_coords", chunks={"time": 24})
    uv_old = standardize_uv_dataset(uv_old)
    uv_old["time"] = uv_old["time"] - pd.Timedelta(hours=6)
    uv_old = uv_old.sel(level=850)
    uv_old = uv_old.where(
        (uv_old.time.dt.month.isin(WARM_MONTHS)) & (uv_old.time.dt.year.isin(range(1979, 2023))), drop=True
    )

    print("  Loading 2022-2025 winds...")
    new_files = list_nc_files(new_uv_dir)
    if len(new_files) == 0:
        raise FileNotFoundError(f"No .nc files found in {new_uv_dir}")
    uv_new = xr.open_mfdataset(new_files, combine="by_coords", chunks={"time": 24})
    uv_new = standardize_uv_dataset(uv_new)
    uv_new["time"] = uv_new["time"] - pd.Timedelta(hours=6)
    uv_new = uv_new.sel(level=850)
    uv_new = uv_new.where(
        (uv_new.time.dt.month.isin(WARM_MONTHS)) & (uv_new.time.dt.year.isin(range(2022, 2026))), drop=True
    )

    print("  Combining...")
    winds_full = xr.concat([uv_old, uv_new], dim="time", join="exact").sortby("time")
    t = pd.Index(winds_full.time.values)
    dupes = t.duplicated(keep="first")
    if dupes.any():
        winds_full = winds_full.isel(time=~xr.DataArray(dupes, dims="time"))
    return winds_full


# ======================================================================
# STEP 0: load production master, build the threshold list
# ======================================================================
print("=" * 70)
print("STEP 0: loading production master + building threshold list")
print("=" * 70)
print(f"Loading {MASTER_PATH} ...")
master = pd.read_pickle(MASTER_PATH)
required_cols = ["date", "latitude", "longitude", "dryape", "wetape", "average_sp"]
missing = [c for c in required_cols if c not in master.columns]
if missing:
    raise ValueError(f"master is missing required columns: {missing}")

candidate_days, dry_counts, wet_counts, N_DOMAIN = daily_counts(master)
print(f"  domain grid points: {N_DOMAIN}, candidate days: {len(candidate_days)}")

THRESHOLD_LIST = [{"label": "grid_pt_20", "grid_pt_threshold": 20.0, "pct_of_domain": round(20 / N_DOMAIN * 100, 3)}]
for pct in PCT_THRESHOLDS:
    THRESHOLD_LIST.append({
        "label": f"pct_{pct}".replace(".", "p"),
        "grid_pt_threshold": pct / 100.0 * N_DOMAIN,
        "pct_of_domain": pct,
    })
THRESHOLD_LIST.sort(key=lambda d: d["pct_of_domain"])
print("Threshold list (sorted by % of domain):")
for t in THRESHOLD_LIST:
    print(f"  {t['label']}: {t['pct_of_domain']}% of domain -> {t['grid_pt_threshold']:.2f} grid points")

# ----------------------------------------------------------------------
# STEP 0b: terrain mask (average_sp), SMI/threshold-independent -- built
# once, reused for every threshold.
# ----------------------------------------------------------------------
avg_sp_grid = master.groupby(["latitude", "longitude"], as_index=False)["average_sp"].mean()
n_below_ground = int((avg_sp_grid["average_sp"] < LEVEL_850_PA).sum())
print(f"  [check] {n_below_ground}/{len(avg_sp_grid)} SGP-domain gridpoints have average_sp < "
      f"{LEVEL_850_PA:.0f} Pa -- these will be masked out of every composite")

# ======================================================================
# STEP 1: per-threshold day classification (cheap, no netCDF access)
# ======================================================================
print("\n" + "=" * 70)
print("STEP 1: per-threshold day classification")
print("=" * 70)

threshold_days = {}
for t in THRESHOLD_LIST:
    dry_mask, wet_mask = classify(dry_counts, wet_counts, t["grid_pt_threshold"])
    dry_days = candidate_days[dry_mask.values]
    wet_days = candidate_days[wet_mask.values]
    threshold_days[t["label"]] = {"dry_days": dry_days, "wet_days": wet_days}
    print(f"  [{t['label']}] {t['pct_of_domain']}% ({t['grid_pt_threshold']:.1f} grid pts): "
          f"dry-preferred days={len(dry_days)}, wet-preferred days={len(wet_days)}")
    if len(dry_days) == 0 or len(wet_days) == 0:
        print(f"    WARNING: at least one regime has ZERO qualifying days at this threshold -- "
              f"its composite will be skipped below.")

# ======================================================================
# STEP 2: load wind data ONCE, composite at 0 LST for every threshold
# ======================================================================
print("\n" + "=" * 70)
print("STEP 2: loading 850 hPa winds (slow -- opening decades of files, once for all thresholds)")
print("=" * 70)
winds_full = load_winds_850_full()
lons = winds_full["longitude"].values
lats = winds_full["latitude"].values


def nearest_idx(arr, val):
    return int(np.argmin(np.abs(arr - val)))


below_ground_mask = np.zeros((len(lats), len(lons)), dtype=bool)
for _, row in avg_sp_grid.iterrows():
    if row["average_sp"] < LEVEL_850_PA:
        i = nearest_idx(lats, row["latitude"])
        j = nearest_idx(lons, row["longitude"])
        below_ground_mask[i, j] = True
print(f"  [check] {below_ground_mask.sum()} wind-grid cells marked below-ground (shared terrain mask)")

print(f"Selecting {HOUR} LST timestamps once...")
ds_hr = winds_full.sel(time=winds_full.time.dt.hour == HOUR)
day_index = pd.DatetimeIndex(ds_hr.time.values).normalize()

composites = {}
for t in THRESHOLD_LIST:
    label = t["label"]
    dry_days = threshold_days[label]["dry_days"]
    wet_days = threshold_days[label]["wet_days"]
    composites[label] = {}
    for cat, days in (("dry", dry_days), ("wet", wet_days)):
        if len(days) == 0:
            composites[label][cat] = None
            continue
        mask = day_index.isin(days)
        n_matched = int(mask.sum())
        print(f"  [{label}/{cat}] {HOUR} LST: matched {n_matched}/{len(days)} days with wind data available")
        u = ds_hr["u"].isel(time=np.where(mask)[0]).mean(dim="time").compute().values.copy()
        v = ds_hr["v"].isel(time=np.where(mask)[0]).mean(dim="time").compute().values.copy()
        u[below_ground_mask] = np.nan
        v[below_ground_mask] = np.nan
        composites[label][cat] = (u, v, np.sqrt(u ** 2 + v ** 2), n_matched)

cache_path = os.path.join(OUT_DIR, "regime_threshold_wind850_comparison_cache.pkl")
with open(cache_path, "wb") as f:
    pickle.dump({
        "hour": HOUR, "n_domain": N_DOMAIN, "lons": lons, "lats": lats,
        "threshold_list": THRESHOLD_LIST, "composites": composites,
        "n_dry_days": {t["label"]: len(threshold_days[t["label"]]["dry_days"]) for t in THRESHOLD_LIST},
        "n_wet_days": {t["label"]: len(threshold_days[t["label"]]["wet_days"]) for t in THRESHOLD_LIST},
    }, f)
print(f"\nSaved composite cache to {cache_path}")

print("\nDone -- compute-only. Plotting split out to "
      "plot_regime_threshold_wind850_comparison_notebook_cell.py.")