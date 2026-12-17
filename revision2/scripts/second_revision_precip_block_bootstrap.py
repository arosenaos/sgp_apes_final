import os
import pickle
import numpy as np
import pandas as pd

# ======================================================================
# Block-bootstrap version of the precipitation term (-P) for the
# moisture budget figure, on the CURRENT (SMI 0.3/0.7, zero-precip-
# screened) master.
#
# Unlike dq/dt and qw, precip needs NO raw ERA5 reprocessing and no
# separate cache -- `daily_precip` already lives directly on the master,
# as an HOURLY (24-point, indices 0-23) array per (date, lat, lon) row --
# confirmed via update_master_revised_ape_logic.py's window_sum(hourly, 0, 6)
# 0-6 LST precip screen, which requires >=6 (not >=8) valid entries.
# This is a DIFFERENT time resolution than the 8-point 3-hourly (0,3,...,21
# LST) grid used by MFC/dq/dt/qw -- plotted here on its own native 24-hour
# x-axis rather than resampled down to match, per instruction.
#
# Exactly as used in the original notebook:
#
#   diurnal_precip_dry = np.vstack(dry_case['daily_precip'].values).mean(axis=0) * hr_to_day
#   diurnal_precip_dry_std = np.vstack(dry_case['daily_precip'].values).std(axis=0, ddof=1) * hr_to_day
#   diurnal_precip_dry_se = diurnal_precip_dry_std / np.sqrt(dry_case.shape[0])
#
# Same block-bootstrap methodology as MFC / dq/dt / qw: non-overlapping
# BLOCK_LENGTH_DAYS blocks built within each year, N_BOOT resampled
# replicates, true [2.5, 97.5] percentile CI (replacing the naive
# std/sqrt(n) approach above).
#
# NOTE on sign: this script saves the RAW precipitation rate (positive
# = rain falling), same convention as the original notebook's
# diurnal_precip_dry/wet. The "-P" sign flip (precip is a moisture SINK
# for the column) is applied in the plotting cell, same pattern as how
# qw800/qw600 are stored raw and negated per-panel via negate_term().
# ======================================================================

HOME = os.path.expanduser("~")
MASTER_PATH = os.path.join(HOME, "master_w_sp_1979_2025_revised_smi_ape_zero_precip_regional5x5_70.pkl")
RESULTS_DIR = os.path.join(HOME, "sensitivity_analyses", "precip_block_bootstrap_regional5x5_70")
os.makedirs(RESULTS_DIR, exist_ok=True)

if os.listdir(RESULTS_DIR):

    raise FileExistsError(f"{RESULTS_DIR} already contains files -- rename or delete it first.")

BLOCK_LENGTH_DAYS = 6
N_BOOT = 1000
RANDOM_SEED = 0
HR_TO_DAY = 24  # matches the original notebook's *hr_to_day scaling


def check_duplicates(df, subset, name):
    n_dupes = int(df.duplicated(subset=subset).sum())
    if n_dupes > 0:
        raise ValueError(f"{name}: {n_dupes} duplicate rows on {subset} -- aborting.")
    print(f"  [check] {name}: no duplicates on {subset} ({len(df)} rows)")


# ----------------------------------------------------------------------
# 1. Load current final master.
# ----------------------------------------------------------------------
print(f"Loading master ({MASTER_PATH})...")
master = pd.read_pickle(MASTER_PATH)
master["date"] = pd.to_datetime(master["date"])
check_duplicates(master, ["date", "latitude", "longitude"], "master")

n_dry = int(master["dryape"].sum())
n_wet = int(master["wetape"].sum())
print(f"  [check] dryape count: {n_dry:,} (expected 353,544)")

print(f"  [check] wetape count: {n_wet:,} (expected 65,652)")

if n_dry != 353544 or n_wet != 65652:

    print("  [WARNING] dryape/wetape counts do not match the expected regional values -- "

          "double check this is the right master before trusting this run's output.")

n_missing = int(master["daily_precip"].isna().sum())
print(f"  daily_precip missing for {n_missing:,} / {len(master):,} rows"
      + (" -- these rows will be dropped from event composites below." if n_missing > 0 else ""))

# ----------------------------------------------------------------------
# 2. Category masks -- dry/wet APE only, rows with missing/malformed
#    precip excluded (malformed = not a proper length-24 array, mirroring
#    update_master_revised_ape_logic.py's is_malformed() check).
# ----------------------------------------------------------------------
def is_well_formed(hourly):
    arr = np.asarray(hourly)
    return arr.ndim == 1 and arr.shape[0] == 24 and not np.any(pd.isna(arr))

well_formed = master["daily_precip"].apply(is_well_formed)
n_malformed = int((~well_formed).sum())
print(f"  malformed/non-24-length daily_precip rows: {n_malformed:,} / {len(master):,} "
      f"({100 * n_malformed / len(master):.4f}%) -- excluded from composites below.")

categories = {
    "dry": (master["dryape"] == True) & well_formed,
    "wet": (master["wetape"] == True) & well_formed,
}

# ----------------------------------------------------------------------
# 3. Global date index + per-date sum/count arrays.
# ----------------------------------------------------------------------
all_dates = pd.Series(sorted(master["date"].unique()))
n_dates_total = len(all_dates)
date_to_idx = {d: i for i, d in enumerate(all_dates)}
print(f"\nTotal unique dates in record: {n_dates_total}")

N_HOURS = 24  # daily_precip is hourly (indices 0-23), unlike the 8-point 3-hourly grid elsewhere

date_sum_arrays = {}
date_count_arrays = {}
naive_stats = {}

for cat_name, mask in categories.items():
    df_cat = master[mask]
    n_total = len(df_cat)
    print(f"  category '{cat_name}': n={n_total}, unique dates={df_cat['date'].nunique()}")

    stacked = np.stack(df_cat["daily_precip"].values)
    naive_mean = np.mean(stacked, axis=0) * HR_TO_DAY
    naive_se = (np.std(stacked, axis=0, ddof=1) * HR_TO_DAY) / np.sqrt(n_total)
    naive_stats[cat_name] = {"mean": naive_mean, "se": naive_se, "n": n_total}

    per_date_sum = df_cat.groupby("date")["daily_precip"].apply(lambda s: np.stack(s.values).sum(axis=0))
    per_date_count = df_cat.groupby("date").size()

    sum_arr = np.zeros((n_dates_total, N_HOURS))
    count_arr = np.zeros(n_dates_total)
    for d, s in per_date_sum.items():
        sum_arr[date_to_idx[d]] = s
    for d, c in per_date_count.items():
        count_arr[date_to_idx[d]] = c

    date_sum_arrays[cat_name] = sum_arr
    date_count_arrays[cat_name] = count_arr

# ----------------------------------------------------------------------
# 4. Build non-overlapping within-year blocks.
# ----------------------------------------------------------------------
year_of_date = all_dates.dt.year
blocks_idx = []
for year in sorted(year_of_date.unique()):
    idx_this_year = np.where(year_of_date.values == year)[0]
    n_full_blocks = len(idx_this_year) // BLOCK_LENGTH_DAYS
    for b in range(n_full_blocks):
        blocks_idx.append(idx_this_year[b * BLOCK_LENGTH_DAYS:(b + 1) * BLOCK_LENGTH_DAYS])
blocks_idx_arr = np.stack(blocks_idx)
n_blocks = blocks_idx_arr.shape[0]
print(f"Built {n_blocks} blocks of {BLOCK_LENGTH_DAYS} consecutive days each")

# ----------------------------------------------------------------------
# 5. Block bootstrap.
# ----------------------------------------------------------------------
rng = np.random.default_rng(RANDOM_SEED)
boot_means = {cat_name: np.empty((N_BOOT, N_HOURS)) for cat_name in naive_stats}

for rep in range(N_BOOT):
    sampled_block_ids = rng.integers(0, n_blocks, size=n_blocks)
    resampled_date_idx = blocks_idx_arr[sampled_block_ids].ravel()
    mult = np.bincount(resampled_date_idx, minlength=n_dates_total)

    for cat_name in naive_stats:
        sum_arr = date_sum_arrays[cat_name]
        count_arr = date_count_arrays[cat_name]
        total_sum = mult @ sum_arr
        total_count = mult @ count_arr
        boot_means[cat_name][rep] = (total_sum / total_count if total_count.min() > 0 else np.nan) * HR_TO_DAY

    if (rep + 1) % 200 == 0:
        print(f"  bootstrap replicate {rep + 1}/{N_BOOT} done")

# ----------------------------------------------------------------------
# 6. Summarize + save.
# ----------------------------------------------------------------------
bootstrap_stats = {}
for cat_name, reps_arr in boot_means.items():
    lo, hi = np.percentile(reps_arr, [2.5, 97.5], axis=0)
    boot_std = np.std(reps_arr, axis=0, ddof=1)
    naive = naive_stats[cat_name]
    bootstrap_stats[cat_name] = {
        "mean": naive["mean"], "n": naive["n"],
        "naive_se": naive["se"],
        "boot_lo": lo, "boot_hi": hi, "boot_std": boot_std,
    }
    print(f"({cat_name}): n={naive['n']}, mean={np.round(naive['mean'], 3).tolist()}")

hours = np.arange(N_HOURS)  # native hourly resolution (0-23), NOT the 3-hourly grid used elsewhere
plot_data = {
    "hours": hours,
    "stats": bootstrap_stats,  # {"dry"/"wet": {...}}, raw (positive) precip rate, mm/day
    "block_length_days": BLOCK_LENGTH_DAYS,
    "n_boot": N_BOOT,
    "n_blocks": n_blocks,
}
out_path = os.path.join(RESULTS_DIR, "precip_block_bootstrap_regional5x5_70_plotdata.pkl")
with open(out_path, "wb") as f:
    pickle.dump(plot_data, f)
print(f"\nSaved: {out_path}")
print("Done.")