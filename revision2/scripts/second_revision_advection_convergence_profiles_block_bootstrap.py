import os
import pickle
import numpy as np
import pandas as pd

# ======================================================================
# SECOND REVISION: identical to advection_convergence_profiles_block_bootstrap.py
# (production settings), except it reads the REGIONAL (5x5 neighborhood,
# >=70% same coupling regime) advection/convergence profile folders built by
# second_revision_era5_calculate_horizontal_advection_convergence_single_gridpoint_1979_2025_revised_smi_ape_zero_precip.py,
# and saves to a new plotdata file with regional5x5_70 in its name.
# Refuses to run if that output file already exists.
#
# Computes block-bootstrap 95% CIs for the horizontal moisture advection
# and convergence profiles (zonal/meridional, dry/wet APEs, all 8 hours),
# using the per-date sum/count arrays ("date_agg") saved by the
# advection/convergence production script.
#
# Same methodology as figure1_final_smi_zero_precip_screen.py: non-
# overlapping blocks of BLOCK_LENGTH_DAYS consecutive calendar dates,
# built separately within each year, resampled with replacement across
# N_BOOT replicates -- for consistency between Figure 1 and this figure's
# uncertainty treatment (reviewer 1 comment 4).
#
# This is a COMPUTE-only script (no plotting). Read-only with respect to
# the profile pickles -- does not modify them.
# ======================================================================

HOME = os.path.expanduser("~")

ADV_DIR = os.path.join(HOME, "advection_profiles_single_gridpoint_1979_2025_revised_smi_ape_zero_precip_regional5x5_70")

CONV_DIR = os.path.join(HOME, "convergence_profiles_single_gridpoint_1979_2025_revised_smi_ape_zero_precip_regional5x5_70")

SUPPORT_DIR = os.path.join(HOME, "final_figures_supporting")
os.makedirs(SUPPORT_DIR, exist_ok=True)

PLOTDATA_PATH = os.path.join(SUPPORT_DIR, "advection_convergence_profiles_block_bootstrap_plotdata_regional5x5_70.pkl")

if os.path.exists(PLOTDATA_PATH):
    raise FileExistsError(f"{PLOTDATA_PATH} already exists -- rename or delete it first.")

BLOCK_LENGTH_DAYS = 6
N_BOOT = 1000
RANDOM_SEED = 0

time_labels = ["0lst", "3lst", "6lst", "9lst", "12lst", "15lst", "18lst", "21lst"]

# ----------------------------------------------------------------------
# Load all 8 hours of both advection and convergence profile pickles.
# ----------------------------------------------------------------------
raw = {}
for time_label in time_labels:
    with open(os.path.join(ADV_DIR, f"{time_label}_advection_profile.pkl"), "rb") as f:
        adv = pickle.load(f)
    with open(os.path.join(CONV_DIR, f"{time_label}_convergence_profile.pkl"), "rb") as f:
        conv = pickle.load(f)

    for name, payload in [("adv", adv), ("conv", conv)]:
        if "date_agg" not in payload:
            raise ValueError(
                f"{time_label} {name} profile pickle has no 'date_agg' -- rerun "
                f"the advection/convergence production script before running this script."
            )

    raw[time_label] = {"adv": adv, "conv": conv}

print(f"Loaded {len(time_labels)} hours x 2 (advection, convergence) profile pickles")

# [check] unique_event_dates must be IDENTICAL across every hour and both
# datasets -- any mismatch means files from different runs got mixed.
ref_dates = raw[time_labels[0]]["adv"]["date_agg"]["unique_event_dates"]
for time_label in time_labels:
    for name in ("adv", "conv"):
        these_dates = raw[time_label][name]["date_agg"]["unique_event_dates"]
        if not np.array_equal(these_dates, ref_dates):
            raise ValueError(
                f"{time_label} {name}: unique_event_dates does not match the reference "
                f"(from {time_labels[0]} adv) -- these profile pickles were not all "
                f"generated in the same run, aborting."
            )
print("  [check] unique_event_dates identical across all 8 hours and both datasets")

unique_event_dates = ref_dates
n_dates_total = len(unique_event_dates)
print(f"  n_dates_total = {n_dates_total:,}")

# [check] sample sizes should match the regional APE counts
n0 = raw[time_labels[0]]["adv"]["meta"]["n_samples"]
print(f"  [check] n_samples @ 0lst: dry={n0['dry']:,}, wet={n0['wet']:,} "
      f"(expected 353,544 / 65,652 minus any edge-stencil exclusions)")

# ----------------------------------------------------------------------
# Build non-overlapping blocks of BLOCK_LENGTH_DAYS consecutive dates,
# within each year.
# ----------------------------------------------------------------------
dates_series = pd.Series(unique_event_dates)
year_of_date = pd.to_datetime(dates_series).dt.year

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

# ----------------------------------------------------------------------
# Collect every (hour, dataset, component, category) sum/count array.
# ----------------------------------------------------------------------
all_keys = []  # (time_label, dataset, component, cat)
sum_arrays = {}
count_arrays = {}
point_means = {}
nlev_by_key = {}

for time_label in time_labels:
    for dataset in ("adv", "conv"):
        payload = raw[time_label][dataset]
        for component in ("zonal", "meridional"):
            for cat in ("dry", "wet"):
                sum_arr, count_arr = payload["date_agg"][component][cat]
                key = (time_label, dataset, component, cat)
                all_keys.append(key)
                sum_arrays[key] = sum_arr
                count_arrays[key] = count_arr
                nlev_by_key[key] = sum_arr.shape[1]
                point_means[key] = np.array(payload[component]["mean"][cat])

print(f"Collected {len(all_keys)} (hour, dataset, component, category) series to bootstrap")

# "total" keys -- sum of all four components, computed from the JOINT
# per-replicate sum (components share resampled dates within a replicate).
total_keys = []
for time_label in time_labels:
    for cat in ("dry", "wet"):
        key = (time_label, "total", "sum", cat)
        total_keys.append(key)
        component_keys = [
            (time_label, "adv", "meridional", cat),
            (time_label, "adv", "zonal", cat),
            (time_label, "conv", "meridional", cat),
            (time_label, "conv", "zonal", cat),
        ]
        point_means[key] = sum(point_means[ck] for ck in component_keys)
        nlev_by_key[key] = nlev_by_key[component_keys[0]]

print(f"Added {len(total_keys)} 'total' (sum-of-4-components) series")

# ----------------------------------------------------------------------
# Block bootstrap -- same replicate resampling reused across every key.
# ----------------------------------------------------------------------
rng = np.random.default_rng(RANDOM_SEED)
boot_means = {key: np.empty((N_BOOT, nlev_by_key[key])) for key in all_keys + total_keys}

for rep in range(N_BOOT):
    sampled_block_ids = rng.integers(0, n_blocks, size=n_blocks)
    resampled_date_idx = blocks_idx_arr[sampled_block_ids].ravel()
    mult = np.bincount(resampled_date_idx, minlength=n_dates_total)

    rep_component_means = {}
    for key in all_keys:
        total_sum = mult @ sum_arrays[key]
        total_count = mult @ count_arrays[key]
        with np.errstate(invalid="ignore", divide="ignore"):
            this_mean = np.where(total_count > 0, total_sum / total_count, np.nan)
        boot_means[key][rep] = this_mean
        rep_component_means[key] = this_mean

    for time_label in time_labels:
        for cat in ("dry", "wet"):
            total_key = (time_label, "total", "sum", cat)
            component_keys = [
                (time_label, "adv", "meridional", cat),
                (time_label, "adv", "zonal", cat),
                (time_label, "conv", "meridional", cat),
                (time_label, "conv", "zonal", cat),
            ]
            boot_means[total_key][rep] = sum(rep_component_means[ck] for ck in component_keys)

    if (rep + 1) % 200 == 0:
        print(f"  bootstrap replicate {rep + 1}/{N_BOOT} done")

n_nan_total = 0
for key, reps_arr in boot_means.items():
    n_nan_total += int(np.isnan(reps_arr).sum())
if n_nan_total > 0:
    raise ValueError(f"{n_nan_total} NaN values found across all bootstrap replicates -- aborting.")
print(f"  [check] all {N_BOOT} bootstrap replicates are NaN-free across every series/level")

# ----------------------------------------------------------------------
# Percentile CIs + point-in-CI sanity check
# ----------------------------------------------------------------------
stats = {}
n_outside_total = 0
for key, reps_arr in boot_means.items():
    lo, hi = np.percentile(reps_arr, [2.5, 97.5], axis=0)
    point = point_means[key]
    stats[key] = (point, lo, hi)
    outside = (point < lo) | (point > hi)
    if outside.any():
        n_outside_total += int(outside.sum())

print(f"  [check] point-estimate-within-CI sanity check: {n_outside_total} (hour,var,level) "
      f"combinations have the point estimate outside its own 95% CI (informational, not fatal)")

# ----------------------------------------------------------------------
# Save plotdata.
# ----------------------------------------------------------------------
plot_data = {
    "time_labels": time_labels,
    "stats": stats,  # {(time_label, dataset, component, cat): (mean, lo, hi)}
    "pressure_pa": {tl: raw[tl]["adv"]["meta"]["pressure_pa"] for tl in time_labels},
    "n_samples": {tl: raw[tl]["adv"]["meta"]["n_samples"] for tl in time_labels},
    "block_length_days": BLOCK_LENGTH_DAYS,
    "n_boot": N_BOOT,
    "n_blocks": n_blocks,
    "random_seed": RANDOM_SEED,
}
with open(PLOTDATA_PATH, "wb") as f:
    pickle.dump(plot_data, f)
print(f"\nSaved: {PLOTDATA_PATH}")