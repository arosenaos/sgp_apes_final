import os
import glob
import pickle
import numpy as np
import pandas as pd
import gc
# ======================================================================
# CONFIG
# ======================================================================
# SECOND REVISION (lt800): reads the LT-corrected humidity cache, in which
# the LT is integrated over 800-600 hPa (previously 775-600 hPa), built by
# second_revision_era5_time_tendency_script_fast_terrain_masked_lt800.py
# and second_revision_build_diurnal_q_df_terrain_masked_lt800.py. The BL
# (925-800 hPa) and column values are unchanged from the previous cache.
# Uses the regional (5x5, >=70%) master. Saves to a NEW plotdata path.
#
# TERRAIN-MASKED version of figure1_final_smi_zero_precip_screen.py.
#
# Same revised SMI metric (layers 1+2, 0.3/0.7 thresholds) + symmetric
# zero-0-6-LST-precip screen as the original -- classification logic
# (dryape/wetape/drycoupling/wetcoupling) is completely unchanged, since
# it never depended on int_q/bl_int_q/lt_int_q at all.
#
# The terrain-masked cache can contain NaN diurnal_bl_q/diurnal_lt_q values
# at gridpoints where a layer's pressure window is fully below ground, so
# aggregation uses nansum + per-hour non-NaN counts (same pattern as the
# terrain-masked qw/precip/ET scripts).
# ======================================================================
HOME = os.path.expanduser("~")
CACHE_DIR = os.path.join(HOME, "sensitivity_analysis_cache")
DIURNAL_Q_CACHE = os.path.join(CACHE_DIR, "diurnal_q_df_terrain_masked_lt800.pkl")
DIURNAL_Q_CACHE_PARTS_DIR = os.path.join(CACHE_DIR, "diurnal_q_df_terrain_masked_lt800_parts")
MASTER_PATH = os.path.join(HOME, "master_1979_2025_revised_smi_ape_zero_precip_regional5x5_70.pkl")
# Plotdata cache -- NOT a final figure, so it lives in final_figures_supporting.
SUPPORT_DIR = os.path.join(HOME, "final_figures_supporting")
os.makedirs(SUPPORT_DIR, exist_ok=True)
PLOTDATA_PATH = os.path.join(SUPPORT_DIR, "figure1_regional5x5_70_lt800_plotdata.pkl")

if os.path.exists(PLOTDATA_PATH):
    raise FileExistsError(f"{PLOTDATA_PATH} already exists -- rename or delete it first.")

ZERO_EPS = 1e-6  # "zero" 0-6 LST accumulated precip, allowing for float noise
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

# MEMORY: only diurnal_q/diurnal_bl_q/diurnal_lt_q are needed here.
diurnal_q_df = diurnal_q_df[["date", "latitude", "longitude", "diurnal_q", "diurnal_bl_q", "diurnal_lt_q"]]
gc.collect()

n_nan_bl_rows = int(np.isnan(np.stack(diurnal_q_df["diurnal_bl_q"].values)).any(axis=1).sum())
n_nan_lt_rows = int(np.isnan(np.stack(diurnal_q_df["diurnal_lt_q"].values)).any(axis=1).sum())
print(f"  [info] rows with any NaN in diurnal_bl_q: {n_nan_bl_rows:,} / {len(diurnal_q_df):,}, "
      f"diurnal_lt_q: {n_nan_lt_rows:,} / {len(diurnal_q_df):,}")

print("Loading master (regional 5x5, >=70%; revised SMI, layer 1+2, 0.3/0.7 thresholds)...")
master = pd.read_pickle(MASTER_PATH)
master["date"] = pd.to_datetime(master["date"])
check_duplicates(master, ["date", "latitude", "longitude"], "master")
required_cols = ["APE", "APE_orig", "dryape", "wetape", "drycoupling", "wetcoupling", "precip_0_6"]
missing = [c for c in required_cols if c not in master.columns]
if missing:
    raise ValueError(f"master is missing required column(s) {missing} -- aborting.")
print(f"  [check] master has all required columns: {required_cols}")

n_before_merge = len(master)
master = master.merge(
    diurnal_q_df[["date", "latitude", "longitude", "diurnal_q", "diurnal_bl_q", "diurnal_lt_q"]],
    on=["date", "latitude", "longitude"], how="left",
)
if len(master) != n_before_merge:
    raise ValueError(f"Merge changed row count from {n_before_merge} to {len(master)} -- aborting.")
print(f"  [check] merge preserved row count: {len(master)}")
del diurnal_q_df

dates_series = pd.to_datetime(master["date"])
master = master[~((dates_series.dt.month == 9) & (dates_series.dt.day == 30))].copy()

# ======================================================================
# CATEGORY MASKS
# ======================================================================
zero_0_6 = master["precip_0_6"] <= ZERO_EPS
master["drycoupling_nonape"] = (~master["APE"]) & master["drycoupling"] & zero_0_6
master["wetcoupling_nonape"] = (~master["APE"]) & master["wetcoupling"] & zero_0_6
groups = {
    "dry": master[master["dryape"] == True],
    "wet": master[master["wetape"] == True],
    "dryc": master[master["drycoupling_nonape"] == True],
    "wetc": master[master["wetcoupling_nonape"] == True],
}
for cat_name, df in groups.items():
    assert len(df) > 0, f"category '{cat_name}' is empty after screen -- aborting."
    print(f"  '{cat_name}': n={len(df)}")

# ======================================================================
# STATS -- non-overlapping block bootstrap over calendar dates, NaN-aware
# ======================================================================
var_cols = [("cwv", "diurnal_q"), ("bl", "diurnal_bl_q"), ("lt", "diurnal_lt_q")]
all_dates = pd.Series(sorted(master["date"].unique()))
n_dates_total = len(all_dates)
date_to_idx = {d: i for i, d in enumerate(all_dates)}
print(f"\nTotal unique dates in record: {n_dates_total}")

date_sum_arrays = {}
date_count_arrays = {}
point_means = {}
point_n = {}
for cat_name, df_cat in groups.items():
    n_total = len(df_cat)
    point_n[cat_name] = n_total
    for var, col in var_cols:
        stacked = np.stack(df_cat[col].values)
        n_valid_rows = int((~np.isnan(stacked).any(axis=1)).sum())
        point_means[(cat_name, var)] = np.nanmean(stacked, axis=0)
        print(f"  '{cat_name}'/{var}: n_valid_rows={n_valid_rows:,}/{n_total:,} "
              f"(dropped {n_total - n_valid_rows:,} fully-NaN rows from the point mean)")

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
    cat_name, var = key
    stats[(var, cat_name)] = (point_means[key], lo, hi)
    point = point_means[key]
    outside = (point < lo) | (point > hi)
    if outside.any():
        print(f"  [WARNING] {key}: point estimate outside its 95% bootstrap CI at hour(s) {list(hours[outside])}")
print("  [check] point-estimate-within-CI sanity check complete (see any WARNING lines above)")

# ======================================================================
# DIFFERENCE (APE minus non-APE control), paired bootstrap
# ======================================================================
diff_pairs = [("dry", "dryc"), ("wet", "wetc")]
diff_stats = {}
for var, _ in var_cols:
    for cat_a, cat_b in diff_pairs:
        reps_diff = boot_means[(cat_a, var)] - boot_means[(cat_b, var)]
        lo_diff, hi_diff = np.percentile(reps_diff, [2.5, 97.5], axis=0)
        point_diff = point_means[(cat_a, var)] - point_means[(cat_b, var)]
        diff_key = f"{cat_a}_minus_{cat_b}"
        diff_stats[(var, diff_key)] = (point_diff, lo_diff, hi_diff)
        outside = (point_diff < lo_diff) | (point_diff > hi_diff)
        if outside.any():
            print(f"  [WARNING] diff {diff_key}/{var}: point estimate outside its 95% paired-bootstrap CI "
                  f"at hour(s) {list(hours[outside])}")
print("  [check] difference (APE minus non-APE) stats computed from paired bootstrap replicates")

# ======================================================================
# SAVE PLOTDATA
# ======================================================================
row_defs = [
    ("cwv", "Total column water vapor"),
    ("bl", "Integrated boundary-layer water vapor (925-800 hPa)"),
    ("lt", "Integrated lower-tropospheric water vapor (800-600 hPa)"),
]
plot_data = {
    "hours": hours,
    "row_defs": row_defs,
    "stats": stats,
    "diff_stats": diff_stats,
    "point_n": point_n,
    "block_length_days": BLOCK_LENGTH_DAYS,
    "n_boot": N_BOOT,
    "n_blocks": n_blocks,
    "screen": "symmetric",
    "terrain_masked": True,
    "lt_layer": "800-600 hPa (includes 800 hPa)",
}
with open(PLOTDATA_PATH, "wb") as f:
    pickle.dump(plot_data, f)
print(f"\nSaved: {PLOTDATA_PATH}")