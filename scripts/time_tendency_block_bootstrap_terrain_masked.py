import os
import glob
import pickle
import numpy as np
import pandas as pd

# ======================================================================
# TERRAIN-MASKED dq/dt (time tendency) block bootstrap -- the last
# unmasked term in the moisture budget figure. Mirrors the exact
# methodology already used for figure1_final_smi_zero_precip_screen_
# terrain_masked.py and compute_qw_vertical_flux_terrain_masked.py:
# same BLOCK_LENGTH_DAYS/N_BOOT/RANDOM_SEED, same NaN-aware per-date
# sum/count arrays (since diurnal_bl_dqdt can now be NaN at gridpoints
# where the BL window is fully below ground -- diurnal_lt_dqdt is
# essentially never NaN, matching the LT window's near-total lack of
# contamination found throughout this analysis).
#
# Source: diurnal_q_df_terrain_masked.pkl (built by
# build_diurnal_q_df_terrain_masked.py from the average_sp-aware partial-
# level integration), which already carries diurnal_bl_dqdt/
# diurnal_lt_dqdt (computed there via vectorized np.gradient -- NaN
# propagates correctly through the derivative wherever the underlying
# diurnal_bl_q/diurnal_lt_q was NaN).
#
# Only dry/wet APEs are needed here (not the coupling controls) since
# that's all the moisture budget figure ever plots. Saves in the exact
# {(cat, var): {"mean", "boot_lo", "boot_hi", ...}} stats-dict shape the
# budget plotting cell already expects from extract_dqdt(), so swapping
# this in is a one-line path change there, same as the qw swap.
# ======================================================================

HOME = os.path.expanduser("~")

DIURNAL_Q_CACHE = os.path.join(HOME, "sensitivity_analysis_cache", "diurnal_q_df_terrain_masked.pkl")
DIURNAL_Q_CACHE_PARTS_DIR = os.path.join(HOME, "sensitivity_analysis_cache", "diurnal_q_df_terrain_masked_parts")
MASTER_PATH = os.path.join(HOME, "master_1979_2025_revised_smi_ape_zero_precip.pkl")
OUT_DIR = os.path.join(HOME, "sensitivity_analyses", "time_tendency_block_bootstrap_terrain_masked")
os.makedirs(OUT_DIR, exist_ok=True)
PLOTDATA_PATH = os.path.join(OUT_DIR, "time_tendency_block_bootstrap_terrain_masked_plotdata.pkl")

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
print("Loading cached diurnal_q_df (terrain-masked)...")
if os.path.exists(DIURNAL_Q_CACHE):
    diurnal_q_df = pd.read_pickle(DIURNAL_Q_CACHE)
elif os.path.isdir(DIURNAL_Q_CACHE_PARTS_DIR):
    print(f"  Loading parts from {DIURNAL_Q_CACHE_PARTS_DIR}")
    part_paths = sorted(glob.glob(os.path.join(DIURNAL_Q_CACHE_PARTS_DIR, "*.pkl")))
    diurnal_q_df = pd.concat([pd.read_pickle(p) for p in part_paths], ignore_index=True)
else:
    raise FileNotFoundError(
        f"Neither {DIURNAL_Q_CACHE} nor {DIURNAL_Q_CACHE_PARTS_DIR} found -- "
        "run build_diurnal_q_df_terrain_masked.py first."
    )
diurnal_q_df["date"] = pd.to_datetime(diurnal_q_df["date"])
check_duplicates(diurnal_q_df, ["date", "latitude", "longitude"], "diurnal_q_df")

# MEMORY: only dq/dt columns are needed here (not diurnal_q/bl_q/lt_q
# themselves, which figure1 already consumed) -- drop the rest right away.
# NOTE: now also keeping diurnal_dqdt (full column / TCWV time tendency),
# needed for the full-column budget residual check (dTCWV/dt = MFC_column
# - P + E), which sidesteps the BL/LT layer-attribution ambiguity for
# -P and E entirely. This is the SAME column already sitting in the
# terrain-masked cache (computed in build_diurnal_q_df_terrain_masked.py
# alongside bl/lt) -- it just wasn't being kept here before.
diurnal_q_df = diurnal_q_df[["date", "latitude", "longitude", "diurnal_dqdt", "diurnal_bl_dqdt", "diurnal_lt_dqdt"]]

n_nan_cwv = int(np.isnan(np.stack(diurnal_q_df["diurnal_dqdt"].values)).any(axis=1).sum())
n_nan_bl = int(np.isnan(np.stack(diurnal_q_df["diurnal_bl_dqdt"].values)).any(axis=1).sum())
n_nan_lt = int(np.isnan(np.stack(diurnal_q_df["diurnal_lt_dqdt"].values)).any(axis=1).sum())
print(f"  [info] rows with any NaN in diurnal_dqdt (column): {n_nan_cwv:,} / {len(diurnal_q_df):,}, "
      f"diurnal_bl_dqdt: {n_nan_bl:,} / {len(diurnal_q_df):,}, "
      f"diurnal_lt_dqdt: {n_nan_lt:,} / {len(diurnal_q_df):,}")

print("Loading master (revised SMI, layer 1+2, 0.3/0.7 thresholds)...")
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
# CATEGORY MASKS -- dry/wet APEs only (budget figure doesn't use coupling)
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
# STATS -- non-overlapping block bootstrap over calendar dates,
# NaN-aware (nansum + per-hour non-NaN counts)
# ======================================================================
var_cols = [("cwv", "diurnal_dqdt"), ("bl", "diurnal_bl_dqdt"), ("lt", "diurnal_lt_dqdt")]
all_dates = pd.Series(sorted(master["date"].unique()))
n_dates_total = len(all_dates)
date_to_idx = {d: i for i, d in enumerate(all_dates)}
print(f"\nTotal unique dates in record: {n_dates_total}")

date_sum_arrays = {}
date_count_arrays = {}
point_stats = {}  # {(cat, var): {"mean": arr, "n_valid": int, "n_total": int}}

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
        per_date_count = df_cat.groupby("date")[col].apply(
            lambda s: np.sum(~np.isnan(np.stack(s.values)), axis=0)
        )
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
            raise ValueError(
                f"'{cat_name}'/{var}: date-count scatter totals {n_scattered} valid cells, "
                f"expected {expected_valid_cells} -- cells lost or double-counted, aborting."
            )
print("  [check] per-date sum/count arrays account for every non-NaN cell in every category/variable")

# non-overlapping blocks of BLOCK_LENGTH_DAYS consecutive dates, within-year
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
        total_sum = mult @ date_sum_arrays[key]
        total_count = mult @ date_count_arrays[key]
        with np.errstate(invalid="ignore", divide="ignore"):
            boot_means[key][rep] = total_sum / total_count
    if (rep + 1) % 200 == 0:
        print(f"  bootstrap replicate {rep + 1}/{N_BOOT} done")

for key, reps_arr in boot_means.items():
    n_nan = int(np.isnan(reps_arr).sum())
    if n_nan > 0:
        raise ValueError(
            f"{key}: {n_nan} NaN values across bootstrap replicates -- some resample had zero "
            f"valid (non-NaN, post-terrain-masking) data for at least one hour. Aborting."
        )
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
        bad_hours = hours[outside]
        print(f"  [WARNING] {key}: point estimate falls outside its 95% bootstrap CI "
              f"at hour(s) {list(bad_hours)} -- inspect before trusting this panel.")
print("  [check] point-estimate-within-CI sanity check complete (see any WARNING lines above)")

plot_data = {
    "hours": hours,
    "stats": stats,  # {(cat, var): {"mean","n_valid","n_total","boot_lo","boot_hi","boot_std"}}
    "block_length_days": BLOCK_LENGTH_DAYS,
    "n_boot": N_BOOT,
    "n_blocks": n_blocks,
    "terrain_masked": True,
}
with open(PLOTDATA_PATH, "wb") as f:
    pickle.dump(plot_data, f)
print(f"\nSaved: {PLOTDATA_PATH}")