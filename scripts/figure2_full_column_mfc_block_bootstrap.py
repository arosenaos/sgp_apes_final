import os
import pickle
import numpy as np
import pandas as pd

# ======================================================================
# FULL-COLUMN MFC (moisture flux convergence), block bootstrapped --
# built to test whether dTCWV/dt = MFC_column - P + E closes better than
# the BL/LT layer-split residuals, since that equation has NO layer-
# attribution ambiguity for -P or E (see conversation: "wait, i think i
# just realized it might only make sense to do a residual on a full
# column?" -- yes, this is why).
#
# Reuses the EXACT same per-hour advection/convergence/surface-term
# pickles as figure2_bl_lt_moisture_budget_block_bootstrap.py (already
# validated, already terrain-masked per-EVENT at data-generation time via
# below_surface = p_levels > avg_sp in the production advection/
# convergence script -- no retrofitting needed here, unlike the q-
# integration pipeline). Does NOT touch or re-derive BL_total/LT_total;
# this script only adds a THIRD vertical window: the full column, defined
# identically to how "cwv"/int_q was built in the original notebook
# (column_pressure_mask = pressure <= 92500 Pa), so this integral covers
# exactly the same levels as diurnal_q_df's diurnal_dqdt.
#
# Surface term is included in COLUMN_total exactly once, the same way
# it's already included in BL_total (it's a lower-boundary correction --
# physically it belongs whenever the integration window's bottom edge is
# the actual surface, whether that window is just the BL or the whole
# column).
# ======================================================================

HOME = os.path.expanduser("~")
ADV_DIR = os.path.join(HOME, "advection_profiles_single_gridpoint_1979_2025_revised_smi_ape_zero_precip")
CONV_DIR = os.path.join(HOME, "convergence_profiles_single_gridpoint_1979_2025_revised_smi_ape_zero_precip")
SFC_DIR = os.path.join(HOME, "surface_term_profiles_single_gridpoint_1979_2025_revised_smi_ape_zero_precip")
SUPPORT_DIR = os.path.join(HOME, "final_figures_supporting")
os.makedirs(SUPPORT_DIR, exist_ok=True)
PLOTDATA_PATH = os.path.join(SUPPORT_DIR, "figure2_full_column_mfc_block_bootstrap_plotdata.pkl")

BLOCK_LENGTH_DAYS = 6
N_BOOT = 1000
RANDOM_SEED = 0

time_labels = ["0lst", "3lst", "6lst", "9lst", "12lst", "15lst", "18lst", "21lst"]

g = 9.81
rho_water = 1000.0
m_to_mm = 1000.0
SFC_TERM_SCALE = 1000.0  # matches figure2_bl_lt_moisture_budget_block_bootstrap.py

# ----------------------------------------------------------------------
# Load all 8 hours of advection, convergence, and surface term pickles.
# ----------------------------------------------------------------------
raw = {}
for time_label in time_labels:
    with open(os.path.join(ADV_DIR, f"{time_label}_advection_profile.pkl"), "rb") as f:
        adv = pickle.load(f)
    with open(os.path.join(CONV_DIR, f"{time_label}_convergence_profile.pkl"), "rb") as f:
        conv = pickle.load(f)
    with open(os.path.join(SFC_DIR, f"{time_label}_surface_term_profile.pkl"), "rb") as f:
        sfc = pickle.load(f)
    raw[time_label] = {"adv": adv, "conv": conv, "sfc": sfc}
print(f"Loaded {len(time_labels)} hours x 3 (advection, convergence, surface term) profile pickles")

ref_dates = raw[time_labels[0]]["adv"]["date_agg"]["unique_event_dates"]
for time_label in time_labels:
    for name in ("adv", "conv", "sfc"):
        these_dates = raw[time_label][name]["date_agg"]["unique_event_dates"]
        if not np.array_equal(these_dates, ref_dates):
            raise ValueError(f"{time_label} {name}: unique_event_dates mismatch -- aborting.")
print("  [check] unique_event_dates identical across all 8 hours and adv/conv/sfc")

unique_event_dates = ref_dates
n_dates_total = len(unique_event_dates)
print(f"  n_dates_total = {n_dates_total:,}")

# ----------------------------------------------------------------------
# FULL COLUMN pressure mask -- matches the original notebook's TCWV
# integration exactly: column_pressure_mask = pressure <= 92500 Pa.
# Same ERA5 source (quvw_US) as the q-integration pipeline, so this is
# the identical set of levels underlying diurnal_dqdt (the "cwv" dq/dt).
# ----------------------------------------------------------------------
pressure_pa = np.array(raw[time_labels[0]]["adv"]["meta"]["pressure_pa"])
pressure_hpa = pressure_pa / 100.0
column_pressure_mask = pressure_hpa <= 925
print(f"  COLUMN levels (<=925 hPa): {sorted(pressure_hpa[column_pressure_mask].tolist())} "
      f"({column_pressure_mask.sum()} of {len(pressure_hpa)} total levels)")


def build_trapz_weights(pressure_subset_pa):
    order = np.argsort(pressure_subset_pa)
    sorted_p = pressure_subset_pa[order]
    dp = np.diff(sorted_p)
    n = len(sorted_p)
    w_sorted = np.zeros(n)
    half_dp = 0.5 * dp
    w_sorted[:-1] += half_dp
    w_sorted[1:] += half_dp
    w = np.zeros(n)
    w[order] = w_sorted
    return w


column_weights_raw = build_trapz_weights(pressure_pa[column_pressure_mask])
column_weights = column_weights_raw / (g * rho_water) * m_to_mm


def report_count_heterogeneity(count_arr, level_mask, label):
    masked_count = count_arr[:, level_mask]
    count_max = masked_count.max(axis=1)
    count_min = masked_count.min(axis=1)
    spread = count_max - count_min
    n_nonuniform = int((spread > 0).sum())
    if n_nonuniform > 0:
        with np.errstate(invalid="ignore", divide="ignore"):
            rel_spread = np.where(count_max > 0, spread / count_max, 0.0)
        print(f"    [info] {label}: {n_nonuniform}/{len(spread)} dates have differing per-level counts "
              f"(expected from surface-pressure masking) | mean relative spread={rel_spread[spread > 0].mean():.1%} | "
              f"max={rel_spread.max():.1%}")


def integrate_mean_from_sums(sum_2d, count_2d, weights):
    with np.errstate(invalid="ignore", divide="ignore"):
        level_means = np.where(count_2d > 0, sum_2d / count_2d, np.nan)
    return float(np.sum(weights * level_means))


# masked_data[(dataset, component, cat)] = (masked_sum, masked_count, weights)  -- one hour at a time
masked_data = {}
for time_label in time_labels:
    for dataset in ("adv", "conv"):
        payload = raw[time_label][dataset]
        for component in ("zonal", "meridional"):
            for cat in ("dry", "wet"):
                sum_arr, count_arr = payload["date_agg"][component][cat]
                label = f"{time_label} COLUMN {dataset} {component} {cat}"
                report_count_heterogeneity(count_arr, column_pressure_mask, label)
                key = (time_label, dataset, component, cat)
                masked_data[key] = (sum_arr[:, column_pressure_mask], count_arr[:, column_pressure_mask], column_weights)
print("Prepared masked (per-level) sum/count arrays for all adv/conv (hour, component, cat) combinations")

# ----------------------------------------------------------------------
# Surface term -- combine zonal+meridional, scale, included in COLUMN
# total exactly once (same treatment as BL_total).
# ----------------------------------------------------------------------
sfc_combined = {}
for time_label in time_labels:
    payload = raw[time_label]["sfc"]
    for cat in ("dry", "wet"):
        zonal_sum, zonal_count = payload["date_agg"]["zonal"][cat]
        merid_sum, merid_count = payload["date_agg"]["meridional"][cat]
        if not np.array_equal(zonal_count, merid_count):
            print(f"    [WARNING] {time_label} sfc {cat}: zonal/meridional counts differ -- using zonal's.")
        combined_sum = (zonal_sum + merid_sum) * SFC_TERM_SCALE
        sfc_combined[(time_label, cat)] = (combined_sum, zonal_count)
print("Combined surface term zonal+meridional (scaled)")

# ----------------------------------------------------------------------
# Blocks (identical construction to the BL/LT script)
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
print(f"Built {n_blocks} blocks of {BLOCK_LENGTH_DAYS} consecutive days each")

leveled_keys = list(masked_data.keys())
flat_keys = [("sfc", *k) for k in sfc_combined.keys()]
all_keys = leveled_keys + flat_keys

sum_arrays = {}
count_arrays = {}
point_means = {}

for key in leveled_keys:
    masked_sum, masked_count, weights = masked_data[key]
    point_level_sum = masked_sum.sum(axis=0)
    point_level_count = masked_count.sum(axis=0)
    point_means[key] = integrate_mean_from_sums(point_level_sum, point_level_count, weights)

for k, (sum_arr, count_arr) in sfc_combined.items():
    key = ("sfc", *k)
    sum_arrays[key] = sum_arr
    count_arrays[key] = count_arr
    point_means[key] = float(np.sum(sum_arr) / np.sum(count_arr))

print(f"Collected {len(all_keys)} individual series to bootstrap ({len(leveled_keys)} leveled, {len(flat_keys)} flat)")

column_total_keys = []
for time_label in time_labels:
    for cat in ("dry", "wet"):
        col_key = (time_label, "COLUMN_total", cat)
        column_total_keys.append(col_key)
        col_components = [
            (time_label, "adv", "zonal", cat),
            (time_label, "adv", "meridional", cat),
            (time_label, "conv", "zonal", cat),
            (time_label, "conv", "meridional", cat),
            ("sfc", time_label, cat),
        ]
        point_means[col_key] = sum(point_means[ck] for ck in col_components)
print(f"Added {len(column_total_keys)} COLUMN_total series")

# ----------------------------------------------------------------------
# Block bootstrap
# ----------------------------------------------------------------------
rng = np.random.default_rng(RANDOM_SEED)
boot_means = {key: np.empty(N_BOOT) for key in all_keys + column_total_keys}

for rep in range(N_BOOT):
    sampled_block_ids = rng.integers(0, n_blocks, size=n_blocks)
    resampled_date_idx = blocks_idx_arr[sampled_block_ids].ravel()
    mult = np.bincount(resampled_date_idx, minlength=n_dates_total)

    rep_means = {}
    for key in leveled_keys:
        masked_sum, masked_count, weights = masked_data[key]
        rep_level_sum = mult @ masked_sum
        rep_level_count = mult @ masked_count
        this_mean = integrate_mean_from_sums(rep_level_sum, rep_level_count, weights)
        boot_means[key][rep] = this_mean
        rep_means[key] = this_mean

    for key in flat_keys:
        total_sum = mult @ sum_arrays[key]
        total_count = mult @ count_arrays[key]
        with np.errstate(invalid="ignore", divide="ignore"):
            this_mean = total_sum / total_count if total_count > 0 else np.nan
        boot_means[key][rep] = this_mean
        rep_means[key] = this_mean

    for time_label in time_labels:
        for cat in ("dry", "wet"):
            col_key = (time_label, "COLUMN_total", cat)
            col_components = [
                (time_label, "adv", "zonal", cat),
                (time_label, "adv", "meridional", cat),
                (time_label, "conv", "zonal", cat),
                (time_label, "conv", "meridional", cat),
                ("sfc", time_label, cat),
            ]
            boot_means[col_key][rep] = sum(rep_means[ck] for ck in col_components)

    if (rep + 1) % 200 == 0:
        print(f"  bootstrap replicate {rep + 1}/{N_BOOT} done")

n_nan_total = sum(int(np.isnan(v).sum()) for v in boot_means.values())
if n_nan_total > 0:
    raise ValueError(f"{n_nan_total} NaN values found across bootstrap replicates -- aborting.")
print(f"  [check] all {N_BOOT} bootstrap replicates are NaN-free")

stats = {}
n_outside_total = 0
for key, reps_arr in boot_means.items():
    lo, hi = np.percentile(reps_arr, [2.5, 97.5])
    point = point_means[key]
    stats[key] = (point, lo, hi)
    if point < lo or point > hi:
        n_outside_total += 1
print(f"  [check] point-estimate-outside-CI count: {n_outside_total} (informational)")

print("\nCOLUMN_total point estimates (mm/day):")
for time_label in time_labels:
    for cat in ("dry", "wet"):
        point, lo, hi = stats[(time_label, "COLUMN_total", cat)]
        print(f"  {time_label} {cat}: {point:.3f} [{lo:.3f}, {hi:.3f}]")

plot_data = {
    "time_labels": time_labels,
    "stats": stats,  # individual keys + (time_label, "COLUMN_total", cat) keys
    "block_length_days": BLOCK_LENGTH_DAYS,
    "n_boot": N_BOOT,
    "n_blocks": n_blocks,
    "random_seed": RANDOM_SEED,
    "column_pressure_hpa": pressure_hpa[column_pressure_mask].tolist(),
}
with open(PLOTDATA_PATH, "wb") as f:
    pickle.dump(plot_data, f)
print(f"\nSaved: {PLOTDATA_PATH}")
