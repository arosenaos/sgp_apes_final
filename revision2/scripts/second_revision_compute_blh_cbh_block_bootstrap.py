import os
import glob
import pickle
import numpy as np
import pandas as pd
import xarray as xr

# ======================================================================
# SECOND REVISION: identical to compute_blh_cbh_block_bootstrap.py,
# except MASTER_PATH points at the regional (5x5 neighborhood, >=70% same
# coupling regime) master, outputs go to
# blh_cbh_block_bootstrap_regional5x5_70/ with regional5x5_70 in the
# plotdata file name, and the dry/wet APE counts are checked against the
# expected regional values. Refuses to run if that output folder already
# contains files.
#
# Recreates the submitted Figure 4 (diurnal cycle of boundary layer
# height (BLH) and cloud base height (CBH) for dry vs. wet APEs,
# era5_blheight_and_cloudbase.ipynb) on the REVISED master
# (master_w_sp_1979_2025_revised_smi_ape_zero_precip.pkl), replacing the
# original notebook's naive normal-approximation CI (mean +/- 1.96*SE)
# with a proper block bootstrap -- same methodology as
# compute_cloud_cover_block_bootstrap.py / everywhere else in this
# revision (non-overlapping 6-day blocks within each year, 1000
# replicates, 2.5/97.5 percentile CI).
#
# Original notebook pipeline being reproduced:
#   - load era5_sl_blheight_and_cloudbase/*.nc (blh, cbh)
#   - shift valid_time -6h (UTC -> LST), drop April
#   - merge onto master by (date, latitude, longitude)
#   - convert m -> km (/1000)
#   - dry/wet APE composite = simple mean across events at each of the
#     24 local hours, naive SE
#
# SPEEDUPS: dask-chunked load (chunks={"time": 24}); per-date sum/count
# arrays built once per (category, variable) and reused for the point
# estimate AND every bootstrap replicate (single matrix multiply per
# replicate, no re-stacking of the full per-event array each time).
# ======================================================================

HOME = os.path.expanduser("~")

MASTER_PATH = os.path.join(HOME, "master_w_sp_1979_2025_revised_smi_ape_zero_precip_regional5x5_70.pkl")
BL_PATH = os.path.join(HOME, "data", "era5sgp", "era5_sl_blheight_and_cloudbase")
OUT_DIR = os.path.join(HOME, "sensitivity_analyses", "blh_cbh_block_bootstrap_regional5x5_70")
os.makedirs(OUT_DIR, exist_ok=True)

if os.listdir(OUT_DIR):
    raise FileExistsError(f"{OUT_DIR} already contains files -- rename or delete it first.")

YEAR_START, YEAR_STOP = 1979, 2025
BLOCK_LENGTH_DAYS = 6
N_BOOT = 1000
RANDOM_SEED = 0
N_HOURS = 24
VARS = ["blh", "cbh"]
M_TO_KM = 1000.0

# -----------------------------
# Load + harmonize BLH/CBH data.
# -----------------------------
print("Loading BLH/CBH files...")
bl_files = sorted(glob.glob(os.path.join(BL_PATH, "*.nc")))
if not bl_files:
    raise FileNotFoundError(f"No .nc files found in {BL_PATH}")
bl = xr.open_mfdataset(bl_files, combine="by_coords", chunks={"time": 24})

if "valid_time" in bl.dims or "valid_time" in bl.coords:
    bl = bl.rename({"valid_time": "time"})
bl["time"] = bl["time"] - pd.Timedelta(hours=6)
bl = bl.where(bl["time.month"] != 4, drop=True)
bl = bl.where((bl["time.year"] >= YEAR_START) & (bl["time.year"] <= YEAR_STOP), drop=True)
bl = bl[VARS]

print("Loading into memory...")
bl = bl.load()
print(f"  time range: {pd.Timestamp(bl.time.min().values)} to {pd.Timestamp(bl.time.max().values)}")

# -----------------------------
# Data-completeness diagnostic -- same defensive check used in the
# cloud cover script (per the 2022-2025 wind archive lesson).
# -----------------------------
print("\n[completeness check] distinct hours-of-day present, per year:")
time_index = pd.DatetimeIndex(bl["time"].values)
for yr in range(YEAR_START, YEAR_STOP + 1):
    hrs = sorted(set(time_index[time_index.year == yr].hour))
    n_hrs = len(hrs)
    flag = "" if n_hrs == 24 else "  [WARNING] not 24 distinct hours"
    if n_hrs > 0:
        print(f"  {yr}: {n_hrs} distinct hours{flag}")

# -----------------------------
# ONE combined to_dataframe() pass; convert to km immediately (a linear
# rescaling, so applying it here vs. at the very end on the final
# composite/CI is exactly equivalent, but doing it here means it can't
# accidentally be missed downstream).
# -----------------------------
print("\nBuilding combined dataframe (blh, cbh)...")
df = bl.to_dataframe().reset_index()
df["date"] = df["time"].dt.normalize()
df = df.sort_values("time")
for extra_col in ("expver", "number"):
    if extra_col in df.columns:
        df = df.drop(columns=[extra_col])
for var in VARS:
    df[var] = df[var] / M_TO_KM

print("Building per-(date, lat, lon) hourly arrays...")
daily_dfs = {}
for var in VARS:
    grouped = (
        df.groupby(["date", "latitude", "longitude"])[var]
        .apply(lambda x: x.to_numpy())
        .reset_index(name=var)
    )
    daily_dfs[var] = grouped
    print(f"  {var}: {len(grouped):,} (date, lat, lon) rows")

bl_daily_df = daily_dfs["blh"].merge(daily_dfs["cbh"], on=["date", "latitude", "longitude"], how="outer")
n_dupes = int(bl_daily_df.duplicated(subset=["date", "latitude", "longitude"]).sum())
if n_dupes > 0:
    raise ValueError(f"{n_dupes} duplicate (date, latitude, longitude) rows in bl_daily_df -- aborting.")

# -----------------------------
# Load master, merge.
# -----------------------------
print(f"\nLoading master: {MASTER_PATH}")
with open(MASTER_PATH, "rb") as f:
    master = pickle.load(f)
master["date"] = pd.to_datetime(master["date"])

n_dry = int(master["dryape"].sum())
n_wet = int(master["wetape"].sum())
print(f"  dryape count: {n_dry:,}  |  wetape count: {n_wet:,}")
print(f"  [check] expected (regional 5x5, 70%): 353,544 dry / 65,652 wet -- "
      + ("OK" if (n_dry == 353544 and n_wet == 65652) else "[WARNING] mismatch -- double check MASTER_PATH"))

n_before_merge = len(master)
merged = master.merge(bl_daily_df, on=["date", "latitude", "longitude"], how="left")
if len(merged) != n_before_merge:
    raise ValueError(f"Merge changed row count from {n_before_merge} to {len(merged)} -- aborting.")
print(f"  [check] merge preserved row count: {len(merged):,}")

# -----------------------------
# Completeness filter -- keep only rows with a full 24-hour array
# (matches the original notebook's screen, which used an inner join +
# the same length-24 filter -- functionally identical end result).
# -----------------------------
complete_mask = np.ones(len(merged), dtype=bool)
for var in VARS:
    is_complete = merged[var].apply(lambda x: isinstance(x, np.ndarray) and len(x) == N_HOURS)
    n_dropped = int((~is_complete).sum())
    print(f"  {var}: dropping {n_dropped:,}/{len(merged):,} rows without a full {N_HOURS}-hour array")
    complete_mask &= is_complete.values
merged = merged[complete_mask].reset_index(drop=True)
print(f"  rows remaining after completeness filter: {len(merged):,}")

# -----------------------------
# Category masks, global date index.
# -----------------------------
categories = {"dry": merged["dryape"] == True, "wet": merged["wetape"] == True}
all_dates = pd.Series(sorted(merged["date"].unique()))
n_dates_total = len(all_dates)
date_to_idx = {d: i for i, d in enumerate(all_dates)}
print(f"\nTotal unique dates in record: {n_dates_total}")


def build_date_arrays(df_cat, col, n_bins):
    n_total = len(df_cat)
    valid = df_cat[col].apply(lambda x: isinstance(x, np.ndarray) and len(x) == n_bins)
    n_valid = int(valid.sum())
    stacked = np.stack(df_cat.loc[valid, col].values) if n_valid > 0 else np.zeros((0, n_bins))
    naive_mean = np.nanmean(stacked, axis=0) if n_valid > 0 else np.full(n_bins, np.nan)

    sum_arr = np.zeros((n_dates_total, n_bins))
    count_arr = np.zeros((n_dates_total, n_bins))
    for d, grp in df_cat.loc[valid].groupby("date"):
        arr = np.stack(grp[col].values)
        sum_arr[date_to_idx[d]] = np.nansum(arr, axis=0)
        count_arr[date_to_idx[d]] = np.sum(~np.isnan(arr), axis=0)
    return sum_arr, count_arr, naive_mean, n_total, n_valid


results = {}
for cat_name, mask in categories.items():
    df_cat = merged[mask]
    print(f"\ncategory '{cat_name}': n={len(df_cat):,}")
    for var in VARS:
        sum_arr, count_arr, mean, n_total, n_valid = build_date_arrays(df_cat, var, N_HOURS)
        results[(cat_name, var)] = {
            "sum_arr": sum_arr, "count_arr": count_arr, "mean": mean,
            "n_total": n_total, "n_valid": n_valid,
        }
        print(f"  {var}: n_valid={n_valid:,}/{n_total:,}, mean={np.round(mean, 4).tolist()}")

# -----------------------------
# Build non-overlapping within-year blocks (shared across all var/cat).
# -----------------------------
year_of_date = all_dates.dt.year
blocks_idx = []
for year in sorted(year_of_date.unique()):
    idx_this_year = np.where(year_of_date.values == year)[0]
    n_full_blocks = len(idx_this_year) // BLOCK_LENGTH_DAYS
    for b in range(n_full_blocks):
        blocks_idx.append(idx_this_year[b * BLOCK_LENGTH_DAYS:(b + 1) * BLOCK_LENGTH_DAYS])
blocks_idx_arr = np.stack(blocks_idx)
n_blocks = blocks_idx_arr.shape[0]
print(f"\nBuilt {n_blocks} blocks of {BLOCK_LENGTH_DAYS} consecutive days each")

# -----------------------------
# Block bootstrap.
# -----------------------------
rng = np.random.default_rng(RANDOM_SEED)
boot_keys = [(cat, var) for cat in ("dry", "wet") for var in VARS]
boot_means = {key: np.empty((N_BOOT, N_HOURS)) for key in boot_keys}

for rep in range(N_BOOT):
    sampled_block_ids = rng.integers(0, n_blocks, size=n_blocks)
    resampled_date_idx = blocks_idx_arr[sampled_block_ids].ravel()
    mult = np.bincount(resampled_date_idx, minlength=n_dates_total)

    for cat, var in boot_keys:
        r = results[(cat, var)]
        total_sum = mult @ r["sum_arr"]
        total_count = mult @ r["count_arr"]
        with np.errstate(invalid="ignore", divide="ignore"):
            boot_means[(cat, var)][rep] = total_sum / total_count

    if (rep + 1) % 200 == 0:
        print(f"  bootstrap replicate {rep + 1}/{N_BOOT} done")

n_nan_total = sum(int(np.isnan(v).sum()) for v in boot_means.values())
if n_nan_total > 0:
    print(f"  [WARNING] {n_nan_total} NaN values in bootstrap replicates -- some block/date/hour "
          f"combination had zero valid events. Investigate before trusting this run.")

bootstrap_stats = {}
for (cat, var), reps_arr in boot_means.items():
    lo, hi = np.nanpercentile(reps_arr, [2.5, 97.5], axis=0)
    r = results[(cat, var)]
    bootstrap_stats[(cat, var)] = {
        "mean": r["mean"], "n_valid": r["n_valid"], "n_total": r["n_total"],
        "boot_lo": lo, "boot_hi": hi,
    }
    print(f"({cat}, {var}): n_valid={r['n_valid']:,}, mean={np.round(r['mean'], 3).tolist()}")

plot_data = {
    "hours": np.arange(N_HOURS),
    "stats": bootstrap_stats,  # {(cat, var): {"mean","boot_lo","boot_hi","n_valid","n_total"}}, units km
    "block_length_days": BLOCK_LENGTH_DAYS,
    "n_boot": N_BOOT,
    "n_blocks": n_blocks,
    "n_dates_total": n_dates_total,
}
out_path = os.path.join(OUT_DIR, "blh_cbh_block_bootstrap_regional5x5_70_plotdata.pkl")
with open(out_path, "wb") as f:
    pickle.dump(plot_data, f)
print(f"\nSaved: {out_path}")
print("Done.")