import os
import pickle
import numpy as np
import pandas as pd

# ======================================================================
# Computes block-bootstrap 95% CIs for Figure 2's BL and LT diurnal
# moisture-flux-convergence totals:
#
#   BL total = zon_adv + mer_adv + zon_conv + mer_conv + sfc_term
#              (vertically integrated 800-925 hPa)
#   LT total = zon_adv + mer_adv + zon_conv + mer_conv
#              (vertically integrated 600-800 hPa, no surface term --
#               confirmed from era5_boundary_layer_and_lower_troposphere_
#               separated_moisture_budget-3.ipynb: sfc_term is passed
#               into the LT plotting function but never included in its
#               plotted mfc_total)
#
# Vertical integration uses the same trapezoidal pressure-integral
# formula as the reference notebook's vertically_integrated_profile_in_
# pressure(): integral = sum(0.5*(f[i]+f[i+1])*dp[i]) / (g*rho_water) * 1000,
# applied here directly to the per-date SUM arrays already saved in each
# script's date_agg (valid because the integration is a fixed linear
# combination across pressure levels -- it commutes with summing across
# events/dates, so integrating the saved per-date sums gives the same
# result as integrating each event's profile before aggregating).
#
# Surface term enters as a single already-combined (zonal+meridional)
# quantity, scaled by *1000 to match the mm/day units used everywhere
# else (confirmed: the original notebook loads
# diurnal_sfc_term_1979_2025.pkl and multiplies by 1000 before plotting).
#
# Same block-bootstrap methodology as Figure 1 and the advection/
# convergence profile figure: non-overlapping BLOCK_LENGTH_DAYS blocks
# built per-year, resampled with replacement across N_BOOT replicates,
# same replicate resampling reused across every key within a replicate
# so joint ("total") CIs are computed correctly (not via independent-SE
# quadrature combination).
# ======================================================================

HOME = os.path.expanduser("~")

ADV_DIR = os.path.join(HOME, "advection_profiles_single_gridpoint_1979_2025_revised_smi_tertiles_ape_zero_precip")

CONV_DIR = os.path.join(HOME, "convergence_profiles_single_gridpoint_1979_2025_revised_smi_tertiles_ape_zero_precip")

SFC_DIR = os.path.join(HOME, "surface_term_profiles_single_gridpoint_1979_2025_revised_smi_tertiles_ape_zero_precip")

SUPPORT_DIR = os.path.join(HOME, "final_figures_supporting")
os.makedirs(SUPPORT_DIR, exist_ok=True)

PLOTDATA_PATH = os.path.join(SUPPORT_DIR, "figure2_bl_lt_moisture_budget_block_bootstrap_plotdata_tertiles.pkl")

BLOCK_LENGTH_DAYS = 6
N_BOOT = 1000
RANDOM_SEED = 0

time_labels = ["0lst", "3lst", "6lst", "9lst", "12lst", "15lst", "18lst", "21lst"]

g = 9.81
rho_water = 1000.0
m_to_mm = 1000.0
SFC_TERM_SCALE = 1000.0  # matches the original notebook's `*1000` when loading diurnal_sfc_term for plotting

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

    for name, payload in [("adv", adv), ("conv", conv), ("sfc", sfc)]:
        if "date_agg" not in payload:
            raise ValueError(f"{time_label} {name} profile pickle has no 'date_agg'.")

    raw[time_label] = {"adv": adv, "conv": conv, "sfc": sfc}

print(f"Loaded {len(time_labels)} hours x 3 (advection, convergence, surface term) profile pickles")

# [check] unique_event_dates identical across every hour and all three datasets
ref_dates = raw[time_labels[0]]["adv"]["date_agg"]["unique_event_dates"]
for time_label in time_labels:
    for name in ("adv", "conv", "sfc"):
        these_dates = raw[time_label][name]["date_agg"]["unique_event_dates"]
        if not np.array_equal(these_dates, ref_dates):
            raise ValueError(
                f"{time_label} {name}: unique_event_dates does not match the reference -- "
                f"these profile pickles were not all generated from the same master, aborting."
            )
print("  [check] unique_event_dates identical across all 8 hours and adv/conv/sfc")

unique_event_dates = ref_dates
n_dates_total = len(unique_event_dates)
print(f"  n_dates_total = {n_dates_total:,}")

# ----------------------------------------------------------------------
# Pressure levels + BL/LT masks (matching era5_boundary_layer_and_lower_
# troposphere_separated_moisture_budget-3.ipynb cell 17 exactly:
# bl = 800-925 hPa inclusive, lt = 600-800 hPa with 800 excluded).
# ----------------------------------------------------------------------
pressure_pa = np.array(raw[time_labels[0]]["adv"]["meta"]["pressure_pa"])
pressure_hpa = pressure_pa / 100.0

bl_pressure_mask = (pressure_hpa >= 800) & (pressure_hpa <= 925)
lt_pressure_mask = (pressure_hpa >= 600) & (pressure_hpa < 800)
print(f"  BL levels (800-925 hPa): {pressure_hpa[bl_pressure_mask]}")
print(f"  LT levels (600-800 hPa, 800 excluded): {pressure_hpa[lt_pressure_mask]}")

def build_trapz_weights(pressure_subset_pa):
    """Trapezoidal integration weights, robust to the pressure subset being
    stored in either ascending or descending order (sorts internally, maps
    weights back to the original order)."""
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

bl_weights_raw = build_trapz_weights(pressure_pa[bl_pressure_mask])
lt_weights_raw = build_trapz_weights(pressure_pa[lt_pressure_mask])
# fold in the physical/unit conversion (g, rho_water, mm) once, here
bl_weights = bl_weights_raw / (g * rho_water) * m_to_mm
lt_weights = lt_weights_raw / (g * rho_water) * m_to_mm

# ----------------------------------------------------------------------
# Vertical integration -- IMPORTANT: counts legitimately differ across
# pressure levels here, by design. The advection/convergence production
# script already masks each event's value to NaN at any level below that
# event's own average surface pressure (below_surface = p_levels > avg_sp),
# so higher-elevation events correctly contribute to fewer of the higher-
# pressure (lower-altitude-equivalent) BL levels. That means each level's
# mean must be computed using THAT level's own valid count -- sum_level /
# count_level -- and the trapezoidal weights combine those per-level MEANS,
# not a shared sum divided by some single count. This matches how the
# reference notebook does it too (it integrates an already-computed
# per-level mean profile, never a shared per-date count).
#
# We therefore keep the masked (per-level) sum/count arrays as-is here,
# and defer the per-level-mean-then-integrate computation to wherever a
# point estimate or bootstrap replicate is actually needed.
# ----------------------------------------------------------------------
def report_count_heterogeneity(count_arr, level_mask, label):
    """Purely diagnostic -- confirms the per-level count differences are
    of the kind expected from surface-pressure masking (varies smoothly
    with date-aggregate elevation mix), not a red flag. Does not affect
    the computation."""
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
              f"max={rel_spread.max():.1%} -- each level's own count is used correctly, no data is discarded.")

layer_defs = {"BL": (bl_pressure_mask, bl_weights), "LT": (lt_pressure_mask, lt_weights)}

def integrate_mean_from_sums(sum_2d, count_2d, weights):
    """sum_2d, count_2d: (n_masked_levels,) aggregate sums/counts (already
    reduced over whatever dates/replicate-multiplicities are in play).
    Computes each level's own mean, then combines via trapezoidal weights."""
    with np.errstate(invalid="ignore", divide="ignore"):
        level_means = np.where(count_2d > 0, sum_2d / count_2d, np.nan)
    return float(np.sum(weights * level_means))

# masked_data[(time_label, layer, dataset, component, cat)] = (masked_sum, masked_count, weights)
# masked_sum/masked_count shape: (n_dates_total, n_masked_levels)
masked_data = {}
for time_label in time_labels:
    for layer, (level_mask, weights) in layer_defs.items():
        for dataset in ("adv", "conv"):
            payload = raw[time_label][dataset]
            for component in ("zonal", "meridional"):
                for cat in ("dry", "wet"):
                    sum_arr, count_arr = payload["date_agg"][component][cat]
                    label = f"{time_label} {layer} {dataset} {component} {cat}"
                    report_count_heterogeneity(count_arr, level_mask, label)
                    key = (time_label, layer, dataset, component, cat)
                    masked_data[key] = (sum_arr[:, level_mask], count_arr[:, level_mask], weights)

print("Prepared masked (per-level) sum/count arrays for all adv/conv (hour, layer, component, cat) combinations")

# ----------------------------------------------------------------------
# Surface term: combine zonal+meridional (sum arrays add directly, since
# they share the same count denominator), scale by SFC_TERM_SCALE. Only
# enters the BL total.
# ----------------------------------------------------------------------
sfc_combined = {}
for time_label in time_labels:
    payload = raw[time_label]["sfc"]
    for cat in ("dry", "wet"):
        zonal_sum, zonal_count = payload["date_agg"]["zonal"][cat]
        merid_sum, merid_count = payload["date_agg"]["meridional"][cat]
        if not np.array_equal(zonal_count, merid_count):
            print(f"    [WARNING] {time_label} sfc {cat}: zonal and meridional counts differ per-date -- "
                  f"using zonal's counts.")
        combined_sum = (zonal_sum + merid_sum) * SFC_TERM_SCALE
        sfc_combined[(time_label, cat)] = (combined_sum, zonal_count)

print("Combined surface term zonal+meridional (scaled)")

# ----------------------------------------------------------------------
# Build non-overlapping blocks of BLOCK_LENGTH_DAYS consecutive dates,
# within each year (same as figure1 / advection_convergence bootstrap).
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

# ----------------------------------------------------------------------
# Collect all keys to bootstrap. Two kinds of keys now:
#   - "leveled" keys (adv/conv, vertically integrated): stored in
#     masked_data, need the per-level-mean-then-integrate treatment.
#   - "flat" keys (surface term, no level dimension): simple sum/count.
# ----------------------------------------------------------------------
leveled_keys = list(masked_data.keys())
flat_keys = [("sfc", *k) for k in sfc_combined.keys()]
all_keys = leveled_keys + flat_keys

sum_arrays = {}   # flat keys only
count_arrays = {} # flat keys only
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

# BL/LT total keys
bl_total_keys = []
lt_total_keys = []
for time_label in time_labels:
    for cat in ("dry", "wet"):
        bl_key = (time_label, "BL_total", cat)
        bl_total_keys.append(bl_key)
        bl_components = [
            (time_label, "BL", "adv", "zonal", cat),
            (time_label, "BL", "adv", "meridional", cat),
            (time_label, "BL", "conv", "zonal", cat),
            (time_label, "BL", "conv", "meridional", cat),
            ("sfc", time_label, cat),
        ]
        point_means[bl_key] = sum(point_means[ck] for ck in bl_components)

        lt_key = (time_label, "LT_total", cat)
        lt_total_keys.append(lt_key)
        lt_components = [
            (time_label, "LT", "adv", "zonal", cat),
            (time_label, "LT", "adv", "meridional", cat),
            (time_label, "LT", "conv", "zonal", cat),
            (time_label, "LT", "conv", "meridional", cat),
        ]
        point_means[lt_key] = sum(point_means[ck] for ck in lt_components)

print(f"Added {len(bl_total_keys)} BL_total and {len(lt_total_keys)} LT_total series")

# ----------------------------------------------------------------------
# Block bootstrap -- same replicate resampling reused across every key
# within a given replicate, so the total rows' joint distributions are
# computed correctly.
# ----------------------------------------------------------------------
rng = np.random.default_rng(RANDOM_SEED)
boot_means = {key: np.empty(N_BOOT) for key in all_keys + bl_total_keys + lt_total_keys}

for rep in range(N_BOOT):
    sampled_block_ids = rng.integers(0, n_blocks, size=n_blocks)
    resampled_date_idx = blocks_idx_arr[sampled_block_ids].ravel()
    mult = np.bincount(resampled_date_idx, minlength=n_dates_total)

    rep_means = {}
    for key in leveled_keys:
        masked_sum, masked_count, weights = masked_data[key]
        rep_level_sum = mult @ masked_sum      # (n_masked_levels,)
        rep_level_count = mult @ masked_count  # (n_masked_levels,)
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
            bl_key = (time_label, "BL_total", cat)
            bl_components = [
                (time_label, "BL", "adv", "zonal", cat),
                (time_label, "BL", "adv", "meridional", cat),
                (time_label, "BL", "conv", "zonal", cat),
                (time_label, "BL", "conv", "meridional", cat),
                ("sfc", time_label, cat),
            ]
            boot_means[bl_key][rep] = sum(rep_means[ck] for ck in bl_components)

            lt_key = (time_label, "LT_total", cat)
            lt_components = [
                (time_label, "LT", "adv", "zonal", cat),
                (time_label, "LT", "adv", "meridional", cat),
                (time_label, "LT", "conv", "zonal", cat),
                (time_label, "LT", "conv", "meridional", cat),
            ]
            boot_means[lt_key][rep] = sum(rep_means[ck] for ck in lt_components)

    if (rep + 1) % 200 == 0:
        print(f"  bootstrap replicate {rep + 1}/{N_BOOT} done")

n_nan_total = sum(int(np.isnan(v).sum()) for v in boot_means.values())
if n_nan_total > 0:
    raise ValueError(f"{n_nan_total} NaN values found across bootstrap replicates -- aborting.")
print(f"  [check] all {N_BOOT} bootstrap replicates are NaN-free")

# ----------------------------------------------------------------------
# Percentile CIs
# ----------------------------------------------------------------------
stats = {}
n_outside_total = 0
for key, reps_arr in boot_means.items():
    lo, hi = np.percentile(reps_arr, [2.5, 97.5])
    point = point_means[key]
    stats[key] = (point, lo, hi)
    if point < lo or point > hi:
        n_outside_total += 1

print(f"  [check] point-estimate-outside-CI count: {n_outside_total} (informational)")

plot_data = {
    "time_labels": time_labels,
    "stats": stats,  # individual keys + (time_label, "BL_total"/"LT_total", cat) keys
    "block_length_days": BLOCK_LENGTH_DAYS,
    "n_boot": N_BOOT,
    "n_blocks": n_blocks,
    "random_seed": RANDOM_SEED,
    "bl_pressure_hpa": pressure_hpa[bl_pressure_mask].tolist(),
    "lt_pressure_hpa": pressure_hpa[lt_pressure_mask].tolist(),
}
with open(PLOTDATA_PATH, "wb") as f:
    pickle.dump(plot_data, f)
print(f"\nSaved: {PLOTDATA_PATH}")