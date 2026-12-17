import os
import glob
import pickle
import numpy as np
import pandas as pd
import xarray as xr

# ======================================================================
# Vertical moisture flux terms -(qw)_800hPa, -(qw)_600hPa, and their
# difference -- TERRAIN-MASKED version.
#
# Adds the fix motivated by check_avg_sp_below_qw_levels.py /
# check_below_800hpa_gridpoints.py: 22 gridpoints in the domain's NW
# corner (Sangre de Cristo/Wet Mountains, all at lon -104 to -105) sit
# below the 800hPa pressure surface, and those specific points are
# disproportionately wet-classified (10,932 wetape rows vs 6,503 dryape
# rows from just those 22 points) -- meaning qw800 pulls in non-physical,
# below-terrain-extrapolated ERA5 pressure-level data far more often for
# wet APEs (9.75% of all wet-APE rows) than dry (1.38%). 600hPa showed 0%
# contamination for both categories, so it's masked too (for
# completeness/robustness) but should show no effect.
#
# Masking rule: for each (date, lat, lon) row, if that gridpoint's
# average_sp < 80000 Pa (800hPa), qw800 and the diff (800-600) are set to
# NaN for that row; if average_sp < 60000 Pa (600hPa), qw600 is set to
# NaN. This mirrors exactly what the advection/convergence production
# scripts already do per-level via avg_sp, just applied to two single
# fixed levels instead of a vertically-integrated profile.
#
# Also computes a proper block-bootstrap 95% CI this time (per the
# standing "block bootstrap for all CIs going forward" directive) --
# replacing the simple 1.96*std/sqrt(n) CI compute_qw_vertical_flux.py
# used. Same BLOCK_LENGTH_DAYS/N_BOOT/RANDOM_SEED methodology as
# precip_block_bootstrap.py / time_tendency_block_bootstrap.py.
#
# SPEEDUP: the raw ERA5 load/harmonize/physics/daily-grid-array-building
# steps are kept IDENTICAL to the already-validated
# compute_qw_vertical_flux.py (that logic is what matched the trusted
# pickles to 0.000000 earlier -- rewriting it risks introducing a subtle
# bug for uncertain gain, and it's not actually the bottleneck; the raw
# NetCDF I/O dominates wall-clock time regardless). The one real
# optimization applied here: the point-estimate mean/std AND the
# block-bootstrap CI are both derived from the SAME per-date sum/count
# arrays in a single pass, instead of doing one full dropna()/mean() pass
# for the point estimate and then a second full pass to build the
# per-date bootstrap arrays (which is what a naive combination of the
# existing compute_qw_vertical_flux.py + qw_block_bootstrap.py scripts
# would have done).
# ======================================================================

HOME = os.path.expanduser("~")

MASTER_PATH = os.path.join(HOME, "master_w_sp_1979_2025_revised_smi_ape_zero_precip_regional5x5_70.pkl")
OUT_DIR = os.path.join(HOME, "sensitivity_analyses", "qw_vertical_flux_terrain_masked_regional5x5_70")
os.makedirs(OUT_DIR, exist_ok=True)

if os.listdir(OUT_DIR):

    raise FileExistsError(f"{OUT_DIR} already contains files -- rename or delete it first.")

THRESH_800_PA = 80000.0
THRESH_600_PA = 60000.0
BLOCK_LENGTH_DAYS = 6
N_BOOT = 1000
RANDOM_SEED = 0

# -----------------------------
# Settings -- identical to compute_qw_vertical_flux.py
# -----------------------------
base_path = "/data/rong4/Data/ERA5/3hourly/quvw_US"
years = [str(year) for year in range(1979, 2023)]
LAT_N, LAT_S = 39, 30
LON_W, LON_E = -105, -95
WARM_MONTHS = [5, 6, 7, 8, 9]
w_2022_2025_path = "~/data/era5sgp/era5_ml_w_full_sgp_2022_2025"
q_2022_2025_path = "~/data/era5sgp/era5_ml_q_full_sgp_2022_2025"

g = 9.81


def get_files(folder, component):
    files = glob.glob(os.path.join(base_path, folder, f"era5.{component}.*.nc"))
    return [f for f in files if any(year in f for year in years)]


def list_nc_files(path, contains=None):
    path = os.path.expanduser(path)
    files = sorted(glob.glob(os.path.join(path, "*.nc")))
    if contains is not None:
        files = [f for f in files if contains in os.path.basename(f)]
    return files


def rename_time_level(ds):
    rename_map = {}
    if "valid_time" in ds.dims or "valid_time" in ds.coords:
        rename_map["valid_time"] = "time"
    if "pressure_level" in ds.dims or "pressure_level" in ds.coords:
        rename_map["pressure_level"] = "level"
    return ds.rename(rename_map) if rename_map else ds


def harmonize_subset(ds, year_start, year_stop):
    ds = ds.sel(latitude=slice(LAT_N, LAT_S), longitude=slice(LON_W, LON_E))
    ds["time"] = ds["time"] - pd.Timedelta(hours=6)
    ds = ds.where(
        (ds.time.dt.month.isin(WARM_MONTHS)) &
        (ds.time.dt.year >= year_start) &
        (ds.time.dt.year <= year_stop),
        drop=True,
    )
    return ds


def drop_duplicate_times(ds):
    t = pd.Index(ds.time.values)
    dupes = t.duplicated(keep="first")
    if dupes.any():
        ds = ds.isel(time=~xr.DataArray(dupes, dims="time"))
    return ds


print("Loading Yizhou q/w files (1979-2022)...")
w_files = get_files("vertical_velocity", "vertical_velocity")
q_files = get_files("specific_humidity", "specific_humidity")
qw_yz = xr.open_mfdataset(w_files + q_files, combine="by_coords", chunks={"time": 24})
qw_yz = harmonize_subset(qw_yz, year_start=1979, year_stop=2022)
qw_yz = qw_yz.drop_vars("expver", errors="ignore")

print("Loading 2022-2025 q/w files...")
w_files_new = list_nc_files(w_2022_2025_path)
q_files_new = list_nc_files(q_2022_2025_path)
w_new = xr.open_mfdataset(w_files_new, combine="by_coords", chunks={"time": 24})
q_new = xr.open_mfdataset(q_files_new, combine="by_coords", chunks={"time": 24})
w_new = rename_time_level(w_new)
q_new = rename_time_level(q_new)
w_new = harmonize_subset(w_new, year_start=2022, year_stop=2025)
q_new = harmonize_subset(q_new, year_start=2022, year_stop=2025)
qw_new = xr.merge([q_new, w_new], compat="equals", join="exact")
qw_new = qw_new.drop_vars("expver", errors="ignore")
if "level" in qw_new.coords:
    qw_new = qw_new.sortby("level", ascending=True)
qw_new = qw_new.sortby("time")

common_vars = sorted(set(qw_yz.data_vars) & set(qw_new.data_vars))
qw_yz = qw_yz[common_vars]
qw_new = qw_new[common_vars]
qw = xr.concat([qw_yz, qw_new], dim="time", join="exact").sortby("time")
qw = drop_duplicate_times(qw)

if "level" in qw.coords:
    wanted_levels = [lev for lev in [800, 600] if lev in set(qw["level"].values)]
    if wanted_levels:
        qw = qw.sel(level=wanted_levels)
print("qw ready -- loading into memory...")
qw = qw.load()
print("Loaded.")

qw["qw_mm_day"] = (-(qw["q"] * qw["w"]) / g) * 86400
qw["qw800"] = qw["qw_mm_day"].sel(level=800)
qw["qw600"] = qw["qw_mm_day"].sel(level=600)
qw["qw_800_minus_600"] = qw["qw800"] - qw["qw600"]


def build_daily_grid_df(da, value_name):
    df = da.to_dataframe(name=value_name).reset_index()
    df["day"] = df["time"].dt.normalize()
    df = df.sort_values("time")
    grouped = (
        df.groupby(["day", "latitude", "longitude"])[value_name]
        .apply(lambda x: x.to_numpy())
        .reset_index(name=value_name)
    )
    return grouped.rename(columns={"day": "date"})


print("Building daily grid dataframes...")
diff_daily_grid_df = build_daily_grid_df(qw["qw_800_minus_600"], "qw_800_minus_600_array")
_800qw_daily_grid_df = build_daily_grid_df(qw["qw800"], "qw800")
_600qw_daily_grid_df = build_daily_grid_df(qw["qw600"], "qw600")

print("Merging into one per-(date, lat, lon) dataframe...")
qw_daily_df = diff_daily_grid_df.merge(_800qw_daily_grid_df, on=["date", "latitude", "longitude"], how="outer")
qw_daily_df = qw_daily_df.merge(_600qw_daily_grid_df, on=["date", "latitude", "longitude"], how="outer")
n_dupes = int(qw_daily_df.duplicated(subset=["date", "latitude", "longitude"]).sum())
if n_dupes > 0:
    raise ValueError(f"{n_dupes} duplicate (date, latitude, longitude) rows in qw_daily_df -- aborting.")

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

if "average_sp" not in master.columns:
    raise ValueError("average_sp column not found on master -- cannot apply terrain masking.")

n_before_merge = len(master)
merged = master.merge(
    qw_daily_df[["date", "latitude", "longitude", "qw_800_minus_600_array", "qw800", "qw600"]],
    on=["date", "latitude", "longitude"], how="left",
)
if len(merged) != n_before_merge:
    raise ValueError(f"Merge changed row count from {n_before_merge} to {len(merged)} -- aborting.")
print(f"  [check] merge preserved row count: {len(merged):,}")

# -----------------------------
# Apply terrain masking.
# -----------------------------
below_800 = merged["average_sp"] < THRESH_800_PA
below_600 = merged["average_sp"] < THRESH_600_PA
print(f"\n[masking] rows below 800hPa (qw800, diff set to NaN): {int(below_800.sum()):,} "
      f"({100 * below_800.mean():.4f}%)")
print(f"[masking] rows below 600hPa (qw600 set to NaN): {int(below_600.sum()):,} "
      f"({100 * below_600.mean():.4f}%)")

merged["qw800_masked"] = merged["qw800"]
merged.loc[below_800, "qw800_masked"] = np.nan
merged["qw600_masked"] = merged["qw600"]
merged.loc[below_600, "qw600_masked"] = np.nan
merged["diff_masked"] = merged["qw_800_minus_600_array"]
merged.loc[below_800 | below_600, "diff_masked"] = np.nan

var_cols = [("diff", "diff_masked"), ("qw800", "qw800_masked"), ("qw600", "qw600_masked")]
var_cols_unmasked = [("diff", "qw_800_minus_600_array"), ("qw800", "qw800"), ("qw600", "qw600")]

# -----------------------------
# Category masks, global date index.
# -----------------------------
categories = {"dry": merged["dryape"] == True, "wet": merged["wetape"] == True}
all_dates = pd.Series(sorted(merged["date"].unique()))
n_dates_total = len(all_dates)
date_to_idx = {d: i for i, d in enumerate(all_dates)}
print(f"\nTotal unique dates in record: {n_dates_total}")

# -----------------------------
# Build per-date sum/count arrays ONCE (NaN-aware, i.e. masked rows and
# any pre-existing NaNs are excluded from both the count and the sum),
# for BOTH masked and unmasked variants, reused for the point estimate
# AND the bootstrap -- no redundant second pass over the row-level data.
# -----------------------------
def build_date_arrays(df_cat, col):
    n_total = len(df_cat)
    valid = df_cat[col].notna()
    n_valid = int(valid.sum())
    stacked = np.stack(df_cat.loc[valid, col].values) if n_valid > 0 else np.zeros((0, 8))
    naive_mean = np.nanmean(stacked, axis=0) if n_valid > 0 else np.full(8, np.nan)
    naive_std = np.nanstd(stacked, axis=0, ddof=1) if n_valid > 1 else np.full(8, np.nan)

    sum_arr = np.zeros((n_dates_total, 8))
    count_arr = np.zeros((n_dates_total, 8))
    for d, grp in df_cat.loc[valid].groupby("date"):
        arr = np.stack(grp[col].values)
        sum_arr[date_to_idx[d]] = np.nansum(arr, axis=0)
        count_arr[date_to_idx[d]] = np.sum(~np.isnan(arr), axis=0)
    return sum_arr, count_arr, naive_mean, naive_std, n_total, n_valid


results = {}  # (cat, var, "masked"/"unmasked") -> dict
for cat_name, mask in categories.items():
    df_cat = merged[mask]
    print(f"\ncategory '{cat_name}': n={len(df_cat):,}")
    for var, col in var_cols:
        sum_arr, count_arr, mean, std, n_total, n_valid = build_date_arrays(df_cat, col)
        results[(cat_name, var, "masked")] = {
            "sum_arr": sum_arr, "count_arr": count_arr, "mean": mean, "std": std,
            "n_total": n_total, "n_valid": n_valid,
        }
        print(f"  {var} (masked)  : n_valid={n_valid:,}/{n_total:,} dropped={n_total - n_valid:,}, "
              f"mean={np.round(mean, 4).tolist()}")
    for var, col in var_cols_unmasked:
        sum_arr, count_arr, mean, std, n_total, n_valid = build_date_arrays(df_cat, col)
        results[(cat_name, var, "unmasked")] = {
            "sum_arr": sum_arr, "count_arr": count_arr, "mean": mean, "std": std,
            "n_total": n_total, "n_valid": n_valid,
        }
        print(f"  {var} (unmasked): n_valid={n_valid:,}/{n_total:,} dropped={n_total - n_valid:,}, "
              f"mean={np.round(mean, 4).tolist()}")

# -----------------------------
# Cross-check: unmasked point means here should match the already-trusted
# production run (qw_vertical_flux_revised/_800qw_1979_2025_revised.pkl etc.)
# -----------------------------
# print("\n[cross-check] comparing unmasked composites here against the existing trusted production pickles...")
# QW_DIR_TRUSTED = os.path.join(HOME, "sensitivity_analyses", "qw_vertical_flux_revised")
# with open(os.path.join(QW_DIR_TRUSTED, "_800qw_1979_2025_revised.pkl"), "rb") as f:
#     trusted_800 = pickle.load(f)
# with open(os.path.join(QW_DIR_TRUSTED, "_600qw_1979_2025_revised.pkl"), "rb") as f:
#     trusted_600 = pickle.load(f)
# for cat_name in ("dry", "wet"):
#     mine_800 = results[(cat_name, "qw800", "unmasked")]["mean"]
#     orig_800 = np.asarray(trusted_800[f"_800qw_{cat_name}apes"])
#     max_abs_800 = np.max(np.abs(mine_800 - orig_800))
#     mine_600 = results[(cat_name, "qw600", "unmasked")]["mean"]
#     orig_600 = np.asarray(trusted_600[f"_600qw_{cat_name}apes"])
#     max_abs_600 = np.max(np.abs(mine_600 - orig_600))
#     print(f"  {cat_name} qw800: max abs diff vs trusted = {max_abs_800:.6f} "
#           + ("[OK]" if max_abs_800 < 1e-6 else "[MISMATCH -- investigate]"))
#     print(f"  {cat_name} qw600: max abs diff vs trusted = {max_abs_600:.6f} "
#           + ("[OK]" if max_abs_600 < 1e-6 else "[MISMATCH -- investigate]"))

# -----------------------------
# How much did masking shift the composite? (direct answer to "does this
# fix our residual")
# -----------------------------
print("\n[masking impact] masked vs unmasked composite means:")
for cat_name in ("dry", "wet"):
    for var in ("qw800", "qw600", "diff"):
        m = results[(cat_name, var, "masked")]["mean"]
        u = results[(cat_name, var, "unmasked")]["mean"]
        print(f"  {cat_name} {var}:")
        print(f"    unmasked: {np.round(u, 4).tolist()}")
        print(f"    masked:   {np.round(m, 4).tolist()}")
        print(f"    delta:    {np.round(m - u, 4).tolist()}")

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
# Block bootstrap -- MASKED variants only (that's what goes in the
# figure); unmasked point means above are just for the cross-check/
# comparison printout.
# -----------------------------
rng = np.random.default_rng(RANDOM_SEED)
boot_keys = [(cat, var) for cat in ("dry", "wet") for var in ("diff", "qw800", "qw600")]
boot_means = {key: np.empty((N_BOOT, 8)) for key in boot_keys}

for rep in range(N_BOOT):
    sampled_block_ids = rng.integers(0, n_blocks, size=n_blocks)
    resampled_date_idx = blocks_idx_arr[sampled_block_ids].ravel()
    mult = np.bincount(resampled_date_idx, minlength=n_dates_total)

    for cat, var in boot_keys:
        r = results[(cat, var, "masked")]
        total_sum = mult @ r["sum_arr"]
        total_count = mult @ r["count_arr"]
        with np.errstate(invalid="ignore", divide="ignore"):
            boot_means[(cat, var)][rep] = total_sum / total_count

    if (rep + 1) % 200 == 0:
        print(f"  bootstrap replicate {rep + 1}/{N_BOOT} done")

n_nan_total = sum(int(np.isnan(v).sum()) for v in boot_means.values())
if n_nan_total > 0:
    print(f"  [WARNING] {n_nan_total} NaN values in bootstrap replicates -- some block/date/hour "
          f"combination had zero valid (post-masking) events. Investigate before trusting this run.")

bootstrap_stats = {}
for (cat, var), reps_arr in boot_means.items():
    lo, hi = np.nanpercentile(reps_arr, [2.5, 97.5], axis=0)
    boot_std = np.nanstd(reps_arr, axis=0, ddof=1)
    r = results[(cat, var, "masked")]
    bootstrap_stats[(cat, var)] = {
        "mean": r["mean"], "n_valid": r["n_valid"], "n_total": r["n_total"],
        "boot_lo": lo, "boot_hi": hi, "boot_std": boot_std,
    }
    print(f"({cat}, {var}): n_valid={r['n_valid']:,}, mean={np.round(r['mean'], 3).tolist()}")

hours = np.arange(0, 24, 3)
plot_data = {
    "hours": hours,
    "stats": bootstrap_stats,  # {(cat, var): {...}} -- TERRAIN-MASKED
    "block_length_days": BLOCK_LENGTH_DAYS,
    "n_boot": N_BOOT,
    "n_blocks": n_blocks,
    "thresh_800_pa": THRESH_800_PA,
    "thresh_600_pa": THRESH_600_PA,
}
with open(os.path.join(OUT_DIR, "qw_terrain_masked_block_bootstrap_regional5x5_70_plotdata.pkl"), "wb") as f:
    pickle.dump(plot_data, f)
print(f"\nSaved: {os.path.join(OUT_DIR, 'qw_terrain_masked_block_bootstrap_regional5x5_70_plotdata.pkl')}")

# Legacy dict format, for drop-in compatibility with the existing plotting cell
for var, prefix in [("qw800", "_800qw"), ("qw600", "_600qw")]:
    means = {cat: bootstrap_stats[(cat, var)]["mean"] for cat in ("dry", "wet")}
    with open(os.path.join(OUT_DIR, f"{prefix}_1979_2025_terrain_masked.pkl"), "wb") as f:
        pickle.dump({f"{prefix}_dryapes": means["dry"], f"{prefix}_wetapes": means["wet"]}, f)

print("Done.")
