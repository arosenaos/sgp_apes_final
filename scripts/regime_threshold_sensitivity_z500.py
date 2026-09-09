import os
import glob
import pickle
import numpy as np
import pandas as pd
import xarray as xr

# ======================================================================
# 500 hPa GEOPOTENTIAL HEIGHT -- REGIME GRID-POINT-THRESHOLD SENSITIVITY
# (COMPUTE ONLY)
#
# Companion to regime_threshold_sensitivity_wind850.py -- same threshold
# sweep (fixed SMI layer1+2 0.30/0.70 split, i.e. dryape/wetape read
# straight off the current precip-screened production master; only the
# domain-wide grid-point threshold in classify() varies: the literal
# >20 grid points historically used, plus PCT_THRESHOLDS=[0.5, 1.0, 1.5,
# 2.0, 3.0, 5.0, 7.5, 10.0]% of domain, same list as
# regime_threshold_sensitivity.py / regime_threshold_sensitivity_wind850.py).
#
# 500 hPa geopotential height OLD+NEW merge logic copied EXACTLY from
# compute_z500_composite_new_master_all_hours.py (grid diagnostics,
# longitude-convention normalization, conditional regrid-if-needed,
# post-merge non-NaN sanity check) -- loaded ONCE and reused across every
# threshold. 0 LST only (matches the finalized Figure 7 hour), not all 8
# hours, to keep this consistent with the wind850 companion script.
# ======================================================================

HOME = os.path.expanduser("~")
MASTER_PATH = os.path.join(HOME, "master_w_sp_1979_2025_revised_smi_ape_zero_precip.pkl")
OUT_DIR = os.path.join(HOME, "sensitivity_analyses", "regime_threshold_z500_comparison")
os.makedirs(OUT_DIR, exist_ok=True)

WARM_MONTHS = [5, 6, 7, 8, 9]
LEVEL_500_PA = 50000.0
HOUR = 0  # 0 LST only -- matches the finalized Figure 7
START_YEAR, END_YEAR = 1979, 2025
G = 9.81

GEOPATH_OLD = "/data/rong4/yzhuang/Data/ERA5_1deg/geopotential"
GEOPATH_NEW = os.path.expanduser("~/data/era5sgp/era5_sl_500_geopotential_full_us_2024_and_2025")
LAT_SLICE = slice(50, 25)
LON_SLICE_180 = slice(-125, -65)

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


def load_z500_full():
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
        print("  -> grids differ -- regridding OLD onto NEW's native grid via linear interpolation.")
        z500_old = z500_old.interp(latitude=z500_new["latitude"], longitude=z500_new["longitude"], method="linear")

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
    print(f"  final grid size: n_lon={z500.sizes['longitude']}, n_lat={z500.sizes['latitude']}")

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

    return z500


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

# terrain mask (average_sp), SMI/threshold-independent -- built once.
avg_sp_grid = master.groupby(["latitude", "longitude"], as_index=False)["average_sp"].mean()
n_below_ground = int((avg_sp_grid["average_sp"] < LEVEL_500_PA).sum())
print(f"  [check] {n_below_ground}/{len(avg_sp_grid)} SGP-domain gridpoints have average_sp < "
      f"{LEVEL_500_PA:.0f} Pa (expected ~0 given typical SGP elevation)")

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
# STEP 2: load z500 data ONCE, composite at 0 LST for every threshold
# ======================================================================
print("\n" + "=" * 70)
print("STEP 2: loading 500 hPa geopotential height (slow -- OLD+NEW merge, once for all thresholds)")
print("=" * 70)
z500 = load_z500_full()
lons = z500["longitude"].values
lats = z500["latitude"].values


def nearest_idx(arr, val):
    return int(np.argmin(np.abs(arr - val)))


below_ground_mask = np.zeros((len(lats), len(lons)), dtype=bool)
for _, row in avg_sp_grid.iterrows():
    if row["average_sp"] < LEVEL_500_PA:
        i = nearest_idx(lats, row["latitude"])
        j = nearest_idx(lons, row["longitude"])
        below_ground_mask[i, j] = True
print(f"  [check] {below_ground_mask.sum()} z500-grid cells marked below-ground (shared terrain mask)")

print(f"Selecting {HOUR} LST timestamps once...")
ds_hr = z500.sel(time=z500.time.dt.hour == HOUR)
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
        print(f"  [{label}/{cat}] {HOUR} LST: matched {n_matched}/{len(days)} days with z500 data available")
        z = ds_hr["z"].isel(time=np.where(mask)[0]).mean(dim="time").values.copy()
        z[below_ground_mask] = np.nan
        composites[label][cat] = (z, n_matched)

cache_path = os.path.join(OUT_DIR, "regime_threshold_z500_comparison_cache.pkl")
with open(cache_path, "wb") as f:
    pickle.dump({
        "hour": HOUR, "n_domain": N_DOMAIN, "lons": lons, "lats": lats,
        "level_500_pa": LEVEL_500_PA, "threshold_list": THRESHOLD_LIST, "composites": composites,
        "n_dry_days": {t["label"]: len(threshold_days[t["label"]]["dry_days"]) for t in THRESHOLD_LIST},
        "n_wet_days": {t["label"]: len(threshold_days[t["label"]]["wet_days"]) for t in THRESHOLD_LIST},
    }, f)
print(f"\nSaved composite cache to {cache_path}")

print("\nDone -- compute-only. Plotting split out to "
      "plot_regime_threshold_z500_comparison_notebook_cell.py.")