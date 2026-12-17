import os
import glob
import pickle
import numpy as np
import pandas as pd

# ======================================================================
# SECOND REVISION (lt800): reads the LT-corrected humidity cache
# (diurnal_q_df_terrain_masked_lt800.pkl), in which the LT is integrated
# over 800-600 hPa (previously 775-600 hPa), so diurnal_lt_dqdt is the
# storage tendency of the full 800-600 hPa layer, consistent with the
# vertical fluxes at 800 and 600 hPa. BL and column tendencies are
# unchanged. Regional (5x5, >=70%) master. Saves to a NEW folder/plotdata.
#
# TERRAIN-MASKED dq/dt (time tendency) block bootstrap. Same methodology
# as the Figure 1 composites: BLOCK_LENGTH_DAYS/N_BOOT/RANDOM_SEED, and
# NaN-aware per-date sum/count arrays (diurnal_bl_dqdt is NaN at
# gridpoints where the BL window is fully below ground).
#
# Only dry/wet APEs are needed (the budget figure plots only these).
# Saves in the {(cat, var): {"mean", "boot_lo", "boot_hi", ...}} shape the
# budget plotting cell expects.
# ======================================================================

HOME = os.path.expanduser("~")

DIURNAL_Q_CACHE = os.path.join(HOME, "sensitivity_analysis_cache", "diurnal_q_df_terrain_masked_lt800.pkl")
DIURNAL_Q_CACHE_PARTS_DIR = os.path.join(HOME, "sensitivity_analysis_cache", "diurnal_q_df_terrain_masked_lt800_parts")
MASTER_PATH = os.path.join(HOME, "master_1979_2025_revised_smi_ape_zero_precip_regional5x5_70.pkl")
OUT_DIR = os.path.join(HOME, "sensitivity_analyses", "time_tendency_block_bootstrap_terrain_masked_regional5x5_70_lt800")
os.makedirs(OUT_DIR, exist_ok=True)
PLOTDATA_PATH = os.path.join(OUT_DIR, "time_tendency_block_bootstrap_terrain_masked_regional5x5_70_lt800_plotdata.pkl")

if os.path.exists(PLOTDATA_PATH):
    raise FileExistsError(f"{PLOTDATA_PATH} already exists -- rename or delete it first.")

BLOCK_LENGTH_DAYS = 6
N_BOOT = 1000
RANDOM_SEED = 0
hours = np.arange(0, 24, 3)


def check_duplicates(df, subset, name):
    n_dupes = int(df.duplicated(subset=subset).sum())
    if n_dupes > 0:
        raise ValueError(f"{name}: {n_dupes} duplicate rows on {subset} -- aborting.")
    print(f"  [check] {name}: no duplicates on {subset} ({len(df)} rows)")


# ======================================================================
# LOAD DATA
# ======================================================================
print("Loading cached diurnal_q_df (terrain-masked, LT 800-600 hPa)...")
if os.path.exists(DIURNAL_Q_CACHE):
    diurnal_q_df = pd.read_pickle(DIURNAL_Q_CACHE)
elif os.path.isdir(DIURNAL_Q_CACHE_PARTS_DIR):
    print(f"  Loading parts from {DIURNAL_Q_CACHE_PARTS_DIR}")
    part_paths = sorted(glob.glob(os.path.join(DIURNAL_Q_CACHE_PARTS_DIR, "*.pkl")))
    diurnal_q_df = pd.concat([pd.read_pickle(p) for p in part_paths], ignore_index=True)
else:
    raise FileNotFoundError(
        f"Neither {DIURNAL_Q_CACHE} nor {DIURNAL_Q_CACHE_PARTS_DIR} found -- "
        "run second_revision_build_diurnal_q_df_terrain_masked_lt800.py first."
    )
diurnal_q_df["date"] = pd.to_datetime(diurnal_q_df["date"])
check_duplicates(diurnal_q_df, ["date", "latitude", "longitude"], "diurnal_q_df")

# MEMORY: only the dq/dt columns are needed here (column, BL, LT).
diurnal_q_df = diurnal_q_df[["date", "latitude", "longitude", "diurnal_dqdt", "diurnal_bl_dqdt", "diurnal_lt_dqdt"]]

n_nan_cwv = int(np.isnan(np.stack(diurnal_q_df["diurnal_dqdt"].values)).any(axis=1).sum())
n_nan_bl = int(np.isnan(np.stack(diurnal_q_df["diurnal_bl_dqdt"].values)).any(axis=1).sum())
n_nan_lt = int(np.isnan(np.stack(diurnal_q_df["diurnal_lt_dqdt"].values)).any(axis=1).sum())
print(f"  [info] rows with any NaN in diurnal_dqdt (column): {n_nan_cwv:,} / {len(diurnal_q_df):,}, "
      f"diurnal_bl_dqdt: {n_nan_bl:,} / {len(diurnal_q_df):,}, "
      f"diurnal_lt_dqdt: {n_nan_lt:,} / {len(diurnal_q_df):,}")

print("Loading master (regional 5x5, >=70%; revised SMI, layer 1+2, 0.3/0.7 thresholds)...")
master = pd.read_pickle(MASTER_PATH)
master["date"] = pd.to_datetime(master["date"])
check_duplicates(master, ["date", "latitude", "longitude"], "master")
required_cols = ["dryape", "wetape"]
missing = [c for c in required_cols if c not in master.columns]
if missing:
    raise ValueError(f"master is missing required column(s) {missing} -- aborting.")

n_before_merge = len(master)
master = master.merge(
    diurnal_q_df[["date", "latitude", "longitude", "diurnal_dqdt", "diurnal_bl_dqdt", "diurnal_lt_dqdt"]],
    on=["date", "latitude", "longitude"], how="left",
)
if len(master) != n_before_merge:
    raise ValueError(f"Merge changed row count from {n_before_merge} to {len(master)} -- aborting.")
print(f"  [check] merge preserved row count: {len(master)}")
del diurnal_q_df

dates_series = pd.to_datetime(master["date"])
master = master[~((dates_series.dt.month == 9) & (dates_series.dt.day == 30))].copy()

# ======================================================================
# CATEGORY MASKS -- dry/wet APEs only
# ======================================================================
n_dry = int(master["dryape"].sum())
n_wet = int(master["wetape"].sum())
print(f"  dryape count: {n_dry:,}  |  wetape count: {n_wet:,}")

groups = {
    "dry": master[master["dryape"] == True],
    "wet": master[master["wetape"] == True],
}
for cat_name, df in groups.items():
    assert len(df) > 0, f"category '{cat_name}' is empty -- aborting."
    print(f"  '{cat_name}': n={len(df)}")

# ======================================================================
# STATS -- non-overlapping block bootstrap over calendar dates, NaN-aware
# ======================================================================
var_cols = [("cwv", "diurnal_dqdt"), ("bl", "diurnal_bl_dqdt"), ("lt", "diurnal_lt_dqdt")]
all_dates = pd.Series(sorted(master["date"].unique()))
n_dates_total = len(all_dates)
date_to_idx = {d: i for i, d in enumerate(all_dates)}
print(f"\nTotal unique dates in record: {n_dates_total}")

date_sum_arrays = {}
date_count_arrays = {}
point_stats = {}

for cat_name, df_cat in groups.items():
    n_total = len(df_cat)
    for var, col in var_cols:
        stacked = np.stack(df_cat[col].values)
        n_valid_rows = int((~np.isnan(stacked).any(axis=1)).sum())
        mean_arr = np.nanmean(stacked, axis=0)
        point_stats[(cat_name, var)] = {"mean": mean_arr, "n_valid": n_valid_rows, "n_total": n_total}
        print(f"  '{cat_name}'/{var}: n_valid_rows={n_valid_rows:,}/{n_total:,} "
              f"(dropped {n_total - n_valid_rows:,} fully-NaN rows), mean={np.round(mean_arr, 3).tolist()}")

        per_date_sum = df_cat.groupby("date")[col].apply(lambda s: np.nansum(np.stack(s.values), axis=0))
        per_date_count = df_cat.groupby("date")[col].apply(lambda s: np.sum(~np.isnan(np.stack(s.values)), axis=0))
        sum_arr = np.zeros((n_dates_total, 8))
        count_arr = np.zeros((n_dates_total, 8))
        for d, s in per_date_sum.items():
            sum_arr[date_to_idx[d]] = s
        for d, c in per_date_count.items():
            count_arr[date_to_idx[d]] = c
        date_sum_arrays[(cat_name, var)] = sum_arr
        date_count_arrays[(cat_name, var)] = count_arr

        expected_valid_cells = int((~np.isnan(stacked)).sum())
        n_scattered = int(count_arr.sum())
        if n_scattered != expected_valid_cells:
            raise ValueError(f"'{cat_name}'/{var}: date-count scatter totals {n_scattered} valid cells, "
                             f"expected {expected_valid_cells} -- aborting.")
print("  [check] per-date sum/count arrays account for every non-NaN cell in every category/variable")

year_of_date = all_dates.dt.year
blocks_idx = []
for year in sorted(year_of_date.unique()):
    idx_this_year = np.where(year_of_date.values == year)[0]
    n_full_blocks = len(idx_this_year) // BLOCK_LENGTH_DAYS
    for b in range(n_full_blocks):
        blocks_idx.append(idx_this_year[b * BLOCK_LENGTH_DAYS:(b + 1) * BLOCK_LENGTH_DAYS])
blocks_idx_arr = np.stack(blocks_idx)
n_blocks = blocks_idx_arr.shape[0]
print(f"Built {n_blocks} blocks of {BLOCK_LENGTH_DAYS} consecutive days each "
      f"(covering {n_blocks * BLOCK_LENGTH_DAYS} of {n_dates_total} total days).")

all_keys = list(date_sum_arrays.keys())
rng = np.random.default_rng(RANDOM_SEED)
boot_means = {key: np.empty((N_BOOT, 8)) for key in all_keys}
for rep in range(N_BOOT):
    sampled_block_ids = rng.integers(0, n_blocks, size=n_blocks)
    resampled_date_idx = blocks_idx_arr[sampled_block_ids].ravel()
    mult = np.bincount(resampled_date_idx, minlength=n_dates_total)
    for key in all_keys:
        with np.errstate(invalid="ignore", divide="ignore"):
            boot_means[key][rep] = (mult @ date_sum_arrays[key]) / (mult @ date_count_arrays[key])
    if (rep + 1) % 200 == 0:
        print(f"  bootstrap replicate {rep + 1}/{N_BOOT} done")

for key, reps_arr in boot_means.items():
    n_nan = int(np.isnan(reps_arr).sum())
    if n_nan > 0:
        raise ValueError(f"{key}: {n_nan} NaN values across bootstrap replicates -- aborting.")
print(f"  [check] all {N_BOOT} bootstrap replicates are NaN-free for every category/variable")

stats = {}
for key, reps_arr in boot_means.items():
    lo, hi = np.percentile(reps_arr, [2.5, 97.5], axis=0)
    boot_std = np.std(reps_arr, axis=0, ddof=1)
    p = point_stats[key]
    stats[key] = {
        "mean": p["mean"], "n_valid": p["n_valid"], "n_total": p["n_total"],
        "boot_lo": lo, "boot_hi": hi, "boot_std": boot_std,
    }
    outside = (p["mean"] < lo) | (p["mean"] > hi)
    if outside.any():
        print(f"  [WARNING] {key}: point estimate outside its 95% bootstrap CI at hour(s) {list(hours[outside])}")
print("  [check] point-estimate-within-CI sanity check complete (see any WARNING lines above)")

plot_data = {
    "hours": hours,
    "stats": stats,
    "block_length_days": BLOCK_LENGTH_DAYS,
    "n_boot": N_BOOT,
    "n_blocks": n_blocks,
    "terrain_masked": True,
    "lt_layer": "800-600 hPa (includes 800 hPa)",
}
with open(PLOTDATA_PATH, "wb") as f:
    pickle.dump(plot_data, f)
print(f"\nSaved: {PLOTDATA_PATH}")