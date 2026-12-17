import os
import pickle
import numpy as np
import pandas as pd

# ======================================================================
# SECOND REVISION (lt800, CALENDAR-DAY BLOCKS)
#
# Identical to second_revision_figure2_bl_lt_moisture_budget_block_bootstrap_lt800.py
# (LT level mask includes 800 hPa) EXCEPT for how the bootstrap blocks
# are built:
#   previous: blocks of 6 consecutive APE dates (the profile pickles'
#             unique_event_dates), which can span gaps of several
#             calendar days when APEs are sparse;
#   this run: blocks of 6 consecutive CALENDAR days, built within each
#             warm season from every date in the regional master (Sept 30
#             dropped, as in the humidity composites), matching every
#             other bootstrapped quantity in the analysis.
# The saved per-date sums/counts (APE dates only) are placed into the
# full calendar date axis; dates without APEs contribute zero sum and
# zero count, so POINT ESTIMATES ARE UNCHANGED -- only the CIs can change.
#
# BL total = zon_adv + mer_adv + zon_conv + mer_conv + sfc_term (800-925 hPa)
# LT total = zon_adv + mer_adv + zon_conv + mer_conv (600-800 hPa, 800 included)
#
# Saves to a NEW plotdata path; refuses to overwrite.
# ======================================================================

HOME = os.path.expanduser("~")

ADV_DIR = os.path.join(HOME, "advection_profiles_single_gridpoint_1979_2025_revised_smi_ape_zero_precip_regional5x5_70")
CONV_DIR = os.path.join(HOME, "convergence_profiles_single_gridpoint_1979_2025_revised_smi_ape_zero_precip_regional5x5_70")
SFC_DIR = os.path.join(HOME, "surface_term_profiles_single_gridpoint_1979_2025_revised_smi_ape_zero_precip_regional5x5_70")
MASTER_PATH = os.path.join(HOME, "master_1979_2025_revised_smi_ape_zero_precip_regional5x5_70.pkl")

SUPPORT_DIR = os.path.join(HOME, "final_figures_supporting")
os.makedirs(SUPPORT_DIR, exist_ok=True)
PLOTDATA_PATH = os.path.join(SUPPORT_DIR, "figure2_bl_lt_moisture_budget_block_bootstrap_plotdata_regional5x5_70_lt800.pkl")
if os.path.exists(PLOTDATA_PATH):
    raise FileExistsError(f"{PLOTDATA_PATH} already exists -- rename or delete it first.")

BLOCK_LENGTH_DAYS = 6
N_BOOT = 1000
RANDOM_SEED = 0
time_labels = ["0lst", "3lst", "6lst", "9lst", "12lst", "15lst", "18lst", "21lst"]

g = 9.81
rho_water = 1000.0
m_to_mm = 1000.0
SFC_TERM_SCALE = 1000.0

# ----------------------------------------------------------------------
# Load profile pickles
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

ref_dates = raw[time_labels[0]]["adv"]["date_agg"]["unique_event_dates"]
for time_label in time_labels:
    for name in ("adv", "conv", "sfc"):
        if not np.array_equal(raw[time_label][name]["date_agg"]["unique_event_dates"], ref_dates):
            raise ValueError(f"{time_label} {name}: unique_event_dates does not match the reference -- aborting.")
print("  [check] unique_event_dates identical across all 8 hours and adv/conv/sfc")
event_dates = pd.to_datetime(ref_dates).normalize()
print(f"  APE dates in profile pickles: {len(event_dates):,}")

# ----------------------------------------------------------------------
# Full calendar date axis (warm-season dates in the regional master,
# Sept 30 dropped -- same date set as the humidity composites)
# ----------------------------------------------------------------------
print(f"Loading calendar dates from master: {MASTER_PATH}")
mdates = pd.to_datetime(pd.read_pickle(MASTER_PATH)["date"]).dt.normalize()
mdates = mdates[~((mdates.dt.month == 9) & (mdates.dt.day == 30))]
cal_dates = pd.Series(sorted(mdates.unique()))
n_cal = len(cal_dates)
cal_index = pd.Series(np.arange(n_cal), index=pd.DatetimeIndex(cal_dates))
event_pos = cal_index.reindex(event_dates).values
if np.isnan(event_pos.astype(float)).any():
    raise ValueError("Some APE dates are not in the calendar date list (e.g., Sept 30) -- aborting.")
event_pos = event_pos.astype(int)
print(f"  calendar dates: {n_cal:,} ({len(event_dates):,} with APEs)")


def to_calendar(arr):
    """Place a per-APE-date array (n_event_dates, ...) onto the full calendar axis."""
    full = np.zeros((n_cal,) + arr.shape[1:], dtype=float)
    full[event_pos] = arr
    return full


# ----------------------------------------------------------------------
# Pressure levels + BL/LT masks (LT includes 800 hPa)
# ----------------------------------------------------------------------
pressure_pa = np.array(raw[time_labels[0]]["adv"]["meta"]["pressure_pa"])
pressure_hpa = pressure_pa / 100.0
bl_pressure_mask = (pressure_hpa >= 800) & (pressure_hpa <= 925)
lt_pressure_mask = (pressure_hpa >= 600) & (pressure_hpa <= 800)
print(f"  BL levels (800-925 hPa): {pressure_hpa[bl_pressure_mask]}")
print(f"  LT levels (600-800 hPa, 800 included): {pressure_hpa[lt_pressure_mask]}")


def build_trapz_weights(pressure_subset_pa):
    order = np.argsort(pressure_subset_pa)
    sorted_p = pressure_subset_pa[order]
    dp = np.diff(sorted_p)
    w_sorted = np.zeros(len(sorted_p))
    w_sorted[:-1] += 0.5 * dp
    w_sorted[1:] += 0.5 * dp
    w = np.zeros(len(sorted_p))
    w[order] = w_sorted
    return w


bl_weights = build_trapz_weights(pressure_pa[bl_pressure_mask]) / (g * rho_water) * m_to_mm
lt_weights = build_trapz_weights(pressure_pa[lt_pressure_mask]) / (g * rho_water) * m_to_mm
layer_defs = {"BL": (bl_pressure_mask, bl_weights), "LT": (lt_pressure_mask, lt_weights)}


def integrate_mean_from_sums(sum_levels, count_levels, weights):
    with np.errstate(invalid="ignore", divide="ignore"):
        level_means = np.where(count_levels > 0, sum_levels / count_levels, np.nan)
    return float(np.sum(weights * level_means))


masked_data = {}
for time_label in time_labels:
    for layer, (level_mask, weights) in layer_defs.items():
        for dataset in ("adv", "conv"):
            payload = raw[time_label][dataset]
            for component in ("zonal", "meridional"):
                for cat in ("dry", "wet"):
                    sum_arr, count_arr = payload["date_agg"][component][cat]
                    masked_data[(time_label, layer, dataset, component, cat)] = (
                        to_calendar(np.asarray(sum_arr)[:, level_mask]),
                        to_calendar(np.asarray(count_arr)[:, level_mask]),
                        weights,
                    )
print("Prepared per-level sum/count arrays on the calendar date axis")

sfc_combined = {}
for time_label in time_labels:
    payload = raw[time_label]["sfc"]
    for cat in ("dry", "wet"):
        zonal_sum, zonal_count = payload["date_agg"]["zonal"][cat]
        merid_sum, _ = payload["date_agg"]["meridional"][cat]
        combined_sum = (np.asarray(zonal_sum) + np.asarray(merid_sum)) * SFC_TERM_SCALE
        sfc_combined[(time_label, cat)] = (to_calendar(combined_sum), to_calendar(np.asarray(zonal_count)))
print("Combined surface term zonal+meridional (scaled), on the calendar date axis")

# ----------------------------------------------------------------------
# Calendar-day blocks within each warm season
# ----------------------------------------------------------------------
years = cal_dates.dt.year.values
blocks = []
for yr in sorted(set(years)):
    idx = np.where(years == yr)[0]
    for b in range(len(idx) // BLOCK_LENGTH_DAYS):
        blocks.append(idx[b * BLOCK_LENGTH_DAYS:(b + 1) * BLOCK_LENGTH_DAYS])
blocks = np.stack(blocks)
n_blocks = len(blocks)
print(f"Built {n_blocks} blocks of {BLOCK_LENGTH_DAYS} consecutive calendar days "
      f"(covering {n_blocks * BLOCK_LENGTH_DAYS:,} of {n_cal:,} days)")

# ----------------------------------------------------------------------
# Point estimates (identical to the APE-date-block version)
# ----------------------------------------------------------------------
leveled_keys = list(masked_data.keys())
flat_keys = [("sfc", *k) for k in sfc_combined]
point_means = {}
for key in leveled_keys:
    s, c, w = masked_data[key]
    point_means[key] = integrate_mean_from_sums(s.sum(axis=0), c.sum(axis=0), w)
for k, (s, c) in sfc_combined.items():
    point_means[("sfc", *k)] = float(np.sum(s) / np.sum(c))


def bl_components_for(tl, cat):
    return [(tl, "BL", "adv", "zonal", cat), (tl, "BL", "adv", "meridional", cat),
            (tl, "BL", "conv", "zonal", cat), (tl, "BL", "conv", "meridional", cat), ("sfc", tl, cat)]


def lt_components_for(tl, cat):
    return [(tl, "LT", "adv", "zonal", cat), (tl, "LT", "adv", "meridional", cat),
            (tl, "LT", "conv", "zonal", cat), (tl, "LT", "conv", "meridional", cat)]


bl_total_keys, lt_total_keys = [], []
for tl in time_labels:
    for cat in ("dry", "wet"):
        bl_total_keys.append((tl, "BL_total", cat))
        lt_total_keys.append((tl, "LT_total", cat))
        point_means[(tl, "BL_total", cat)] = sum(point_means[k] for k in bl_components_for(tl, cat))
        point_means[(tl, "LT_total", cat)] = sum(point_means[k] for k in lt_components_for(tl, cat))

# ----------------------------------------------------------------------
# Block bootstrap (same resampled blocks for every key in a replicate)
# ----------------------------------------------------------------------
rng = np.random.default_rng(RANDOM_SEED)
all_keys = leveled_keys + flat_keys + bl_total_keys + lt_total_keys
boot_means = {key: np.empty(N_BOOT) for key in all_keys}
for rep in range(N_BOOT):
    mult = np.bincount(blocks[rng.integers(0, n_blocks, size=n_blocks)].ravel(), minlength=n_cal)
    rep_means = {}
    for key in leveled_keys:
        s, c, w = masked_data[key]
        rep_means[key] = integrate_mean_from_sums(mult @ s, mult @ c, w)
    for k, (s, c) in sfc_combined.items():
        tc = mult @ c
        rep_means[("sfc", *k)] = (mult @ s) / tc if tc > 0 else np.nan
    for key in leveled_keys + flat_keys:
        boot_means[key][rep] = rep_means[key]
    for tl in time_labels:
        for cat in ("dry", "wet"):
            boot_means[(tl, "BL_total", cat)][rep] = sum(rep_means[k] for k in bl_components_for(tl, cat))
            boot_means[(tl, "LT_total", cat)][rep] = sum(rep_means[k] for k in lt_components_for(tl, cat))
    if (rep + 1) % 200 == 0:
        print(f"  bootstrap replicate {rep + 1}/{N_BOOT} done")

n_nan_total = sum(int(np.isnan(v).sum()) for v in boot_means.values())
if n_nan_total > 0:
    raise ValueError(f"{n_nan_total} NaN values found across bootstrap replicates -- aborting.")
print(f"  [check] all {N_BOOT} bootstrap replicates are NaN-free")

stats = {}
for key, reps in boot_means.items():
    lo, hi = np.percentile(reps, [2.5, 97.5])
    stats[key] = (point_means[key], lo, hi)

# quick comparison of CI widths at 12 LST vs. a typical term, for the log
for layer in ("BL_total", "LT_total"):
    for cat in ("dry", "wet"):
        m, lo, hi = stats[("12lst", layer, cat)]
        print(f"  12 LST {layer} {cat}: mean {m:+.2f}, 95% CI [{lo:+.2f}, {hi:+.2f}] mm/day")

plot_data = {
    "time_labels": time_labels,
    "stats": stats,
    "block_length_days": BLOCK_LENGTH_DAYS,
    "block_type": "calendar",
    "n_boot": N_BOOT,
    "n_blocks": n_blocks,
    "random_seed": RANDOM_SEED,
    "bl_pressure_hpa": pressure_hpa[bl_pressure_mask].tolist(),
    "lt_pressure_hpa": pressure_hpa[lt_pressure_mask].tolist(),
    "lt_layer": "800-600 hPa (includes 800 hPa)",
}
with open(PLOTDATA_PATH, "wb") as f:
    pickle.dump(plot_data, f)
print(f"\nSaved: {PLOTDATA_PATH}")