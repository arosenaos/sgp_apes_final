import numpy as np
import os
import xarray as xr
import pandas as pd
import pickle
import glob
import time

# ======================================================================
# FINAL PRODUCTION RUN -- uses the revised master (SMI metric, layers 1+2,
# 0.3/0.7 thresholds; symmetric zero 0-6 LST precip screen; surface
# pressure merged in).
#
# This is the validated consolidated advection+convergence script
# (era5_calculate_horizontal_advection_convergence_single_gridpoint_1979_2025_speedup_vectorized_TEST.py),
# re-pointed at the new master and given new output folder names. The
# vectorized physics matched the original loop-based ground truth exactly
# (advection: 0 mismatches; convergence: residual ~1e-10 floating-point
# noise from batched vs. per-event cos() evaluation, several orders of
# magnitude below anything scientifically meaningful -- see validation
# writeup). No physics or logic changes from the validated TEST version.
#
# Reuses the existing ERA5 hourly q/u/v cache (~/era5_hourly_arrays_cache_1979_2025/)
# since that cache depends only on region/years/hour, not on the master --
# this run should mostly skip ERA5 I/O entirely if all 8 hours are already
# cached from the TEST run.
#
# Writes to brand-new output folders; never touches the TEST folders, the
# original ground-truth folders, or any existing master/pickle.
# ======================================================================

t_script_start = time.time()

# -----------------------------
# Paths / settings
# -----------------------------
home_dir = os.path.expanduser("~")
base_path = "/data/rong4/Data/ERA5/3hourly/quvw_US"

# save_folder_adv = os.path.join(home_dir, "advection_profiles_single_gridpoint_1979_2025_revised_smi_ape_zero_precip")
# save_folder_conv = os.path.join(home_dir, "convergence_profiles_single_gridpoint_1979_2025_revised_smi_ape_zero_precip")

save_folder_adv = os.path.join(home_dir, "advection_profiles_single_gridpoint_1979_2025_revised_smi_ape_zero_precip_regional5x5_70")

save_folder_conv = os.path.join(home_dir, "convergence_profiles_single_gridpoint_1979_2025_revised_smi_ape_zero_precip_regional5x5_70")

os.makedirs(save_folder_adv, exist_ok=True)
os.makedirs(save_folder_conv, exist_ok=True)

for folder in (save_folder_adv, save_folder_conv):

    if os.path.isdir(folder) and os.listdir(folder):

        raise FileExistsError(f"{folder} already contains files -- rename or delete it first.")

# Same cache used by the TEST run -- reused here since it depends only on
# region/years/hour, not on the master.
CACHE_DIR = os.path.join(home_dir, "era5_hourly_arrays_cache_1979_2025")
os.makedirs(CACHE_DIR, exist_ok=True)
USE_CACHE = True

years = [str(year) for year in range(1979, 2023)]  # inclusive 1979-2022

LAT_N, LAT_S = 39.25, 29.75
LON_W, LON_E = -105.25, -94.75
WARM_MONTHS = [5, 6, 7, 8, 9]
time_labels = ["0lst", "3lst", "6lst", "9lst", "12lst", "15lst", "18lst", "21lst"]

PROGRESS_EVERY_CHUNK = 5  # print progress every N chunks within an hour

CHUNK_SIZE = 50000

# -----------------------------
# File listing helpers (unchanged from original)
# -----------------------------
def get_files(folder, component):
    files = glob.glob(os.path.join(base_path, folder, f"era5.{component}.*.nc"))
    return [f for f in files if any(year in f for year in years)]

def list_nc_files(path, contains=None):
    path = os.path.expanduser(path)
    files = sorted(glob.glob(os.path.join(path, "*.nc")))
    if contains is not None:
        files = [f for f in files if contains in os.path.basename(f)]
    return files

# -----------------------------
# Physics: DO NOT CHANGE THE MATH -- validated against the original
# loop-based ground truth (see header comment).
# -----------------------------
def calculate_horizontal_advection_vectorized(u, v, q, cos_lat_center, delta_phi, delta_lambda):
    """
    Batched version of calculate_horizontal_advection_single_gridpoint.

    Parameters
    ----------
    u, v, q : (n_events, nlev, 3, 3) arrays
    cos_lat_center : (n_events,) array
        cos(radians(lat[ilat])) per event.
    delta_phi, delta_lambda : (n_events,) arrays (radians)
        Per-event local grid spacing.

    Returns
    -------
    zonal_adv, merid_adv : (n_events, nlev) arrays
    """
    R = 6371000.0
    seconds_to_day = 86400.0
    i, j = 1, 1

    dqdx = (q[:, :, i, 2] - q[:, :, i, 0]) / (2 * delta_lambda[:, None])
    dqdy = (q[:, :, 2, j] - q[:, :, 0, j]) / (2 * delta_phi[:, None])

    dqdx = dqdx / (R * cos_lat_center[:, None])
    dqdy = dqdy / R

    merid_adv = -(v[:, :, i, j] * dqdy) * seconds_to_day
    zonal_adv = -(u[:, :, i, j] * dqdx) * seconds_to_day
    return zonal_adv, merid_adv

def calculate_horizontal_convergence_vectorized(u, v, q, cos_lat_rows, delta_phi, delta_lambda):
    """
    Batched version of calculate_horizontal_convergence_single_gridpoint.

    Parameters
    ----------
    u, v, q : (n_events, nlev, 3, 3) arrays
    cos_lat_rows : (n_events, 3) array
        cos(radians(lat[ilat-1:ilat+2])) per event -- row 0 = south,
        row 1 = center, row 2 = north.
    delta_phi, delta_lambda : (n_events,) arrays (radians)
        Per-event local grid spacing.

    Returns
    -------
    zonal_conv, merid_conv : (n_events, nlev) arrays
    """
    R = 6371000.0
    seconds_to_day = 86400.0
    i, j = 1, 1

    v_cos = v * cos_lat_rows[:, None, :, None]

    dudx = (u[:, :, i, 2] - u[:, :, i, 0]) / (2 * delta_lambda[:, None])
    dvdy = (v_cos[:, :, 2, j] - v_cos[:, :, 0, j]) / (2 * delta_phi[:, None])

    cos_lat_center = cos_lat_rows[:, 1]
    dudx = dudx / (R * cos_lat_center[:, None])
    dvdy = dvdy / (R * cos_lat_center[:, None])

    zonal_conv = -(q[:, :, i, j] * dudx) * seconds_to_day
    merid_conv = -(q[:, :, i, j] * dvdy) * seconds_to_day
    return zonal_conv, merid_conv

def check_grid_spacing(coord, name):
    """Informational only -- see TEST script for full rationale."""
    diffs = np.diff(coord)
    rel_spread = (diffs.max() - diffs.min()) / np.mean(diffs)
    print(f"  [info] {name} grid spacing: mean={np.mean(diffs):.10f} rad, "
          f"relative spread={rel_spread:.2e} (expected ~1e-5, float32 precision noise)")

def nearest_index_vectorized(grid_vals, query_vals):
    """Vectorized nearest-neighbor index lookup via searchsorted."""
    grid_vals = np.asarray(grid_vals)
    query_vals = np.asarray(query_vals)
    ascending = grid_vals[1] > grid_vals[0]
    g = grid_vals if ascending else grid_vals[::-1]

    idx = np.searchsorted(g, query_vals)
    idx = np.clip(idx, 1, len(g) - 1)
    left_val = g[idx - 1]
    right_val = g[idx]
    choose_left = (query_vals - left_val) <= (right_val - query_vals)
    idx_final = idx - choose_left.astype(int)

    if not ascending:
        idx_final = len(grid_vals) - 1 - idx_final
    return idx_final

def make_empty_profile(p_levels):
    return (
        np.full_like(p_levels, np.nan, dtype=float),
        np.full_like(p_levels, np.nan, dtype=float),
        np.full_like(p_levels, np.nan, dtype=float),
        np.full_like(p_levels, np.nan, dtype=float),
    )

def scatter_to_dates(values, date_idx, n_dates_total, nlev):
    """
    Accumulates a (n_events, nlev) array of per-event, per-level values into
    per-date, per-level sum/count arrays, indexed by a global date index.
    NaN entries (below-surface levels, masked per event) are excluded from
    both the sum and the count at that level -- equivalent to how
    np.nanmean/np.nanstd already treat them elsewhere in this script.

    This preserves exactly the information a block bootstrap over calendar
    dates needs (per-date sums/counts, per level), without having to keep
    every individual event's raw value around.
    """
    finite_mask = ~np.isnan(values)
    values_filled = np.where(finite_mask, values, 0.0)

    sum_arr = np.zeros((n_dates_total, nlev))
    count_arr = np.zeros((n_dates_total, nlev))
    np.add.at(sum_arr, date_idx, values_filled)
    np.add.at(count_arr, date_idx, finite_mask.astype(float))
    return sum_arr, count_arr

def mean_std_or_nan(zonal_stack, merid_stack, p_levels):
    if len(zonal_stack) > 0:
        zonal_mean = np.nanmean(zonal_stack, axis=0)
        merid_mean = np.nanmean(merid_stack, axis=0)
        zonal_std = np.nanstd(zonal_stack, axis=0, ddof=1)
        merid_std = np.nanstd(merid_stack, axis=0, ddof=1)
    else:
        zonal_mean, merid_mean, zonal_std, merid_std = make_empty_profile(p_levels)
    return zonal_mean, merid_mean, zonal_std, merid_std

# -----------------------------
# Load the FINAL revised master (SMI + zero-precip screen + surface
# pressure). This is the one change from the TEST script.
# -----------------------------
# master_path = os.path.join(home_dir, "master_w_sp_1979_2025_revised_smi_ape_zero_precip.pkl")

master_path = os.path.join(home_dir, "master_w_sp_1979_2025_revised_smi_ape_zero_precip_regional5x5_70.pkl")

with open(master_path, "rb") as f:
    master = pickle.load(f)
print("Master loaded")

required_cols = [
    "dryape",
    "wetape",
    "average_sp",
    "date",
    "latitude",
    "longitude",
]

missing = [c for c in required_cols if c not in master.columns]
if missing:
    raise ValueError(
        f"Master missing required columns: {missing}. "
        "Expected surface-pressure-enriched regional master."
    )

print("  [check] master contains required columns including average_sp")

events = master[(master["dryape"] == True) | (master["wetape"] == True)].copy()
print(f"Events only: {len(events)} rows (from {len(master)} total)")

# [check] cross-check against the known funnel-table counts, same as the
# surface-pressure script -- catches loading the wrong master immediately.
n_dryape = int(master["dryape"].sum())
n_wetape = int(master["wetape"].sum())
# print(f"  [check] dryape count: {n_dryape:,} (expected 475,284)")
# print(f"  [check] wetape count: {n_wetape:,} (expected 113,948)")
# if n_dryape != 475284 or n_wetape != 113948:
#     print("  [WARNING] dryape/wetape counts do not match the expected funnel-table values -- "
#           "double check this is the right master before trusting this run's output.")

print(f"  [check] dryape count: {n_dryape:,} (expected 353,544)")

print(f"  [check] wetape count: {n_wetape:,} (expected 65,652)")

if n_dryape != 353544 or n_wetape != 65652:

    print("  [WARNING] dryape/wetape counts do not match the expected regional values -- "

          "double check this is the right master before trusting this run's output.")

events_dates  = pd.to_datetime(events["date"]).values.astype("datetime64[D]")
events_lat    = events["latitude"].values.astype(float)
events_lon    = events["longitude"].values.astype(float)
events_sp     = events["average_sp"].values.astype(float)
events_is_dry = events["dryape"].values.astype(bool)
events_is_wet = events["wetape"].values.astype(bool)
n_events_total = len(events)

# -----------------------------
# Global per-date index, shared across all 8 hours (built once, here --
# NOT per hour), so downstream block-bootstrap CIs (matching the Figure 1
# methodology) can be computed on the vertically-integrated diurnal
# budget terms. Built over every date that has at least one dry OR wet
# APE anywhere -- same event population as the rest of this script, just
# with per-date/per-level sums preserved instead of being immediately
# collapsed into a single mean/std.
# -----------------------------
unique_event_dates = np.array(sorted(pd.unique(events_dates)))
n_dates_total = len(unique_event_dates)
global_date_to_idx = pd.Series(np.arange(n_dates_total), index=pd.Index(unique_event_dates))
events_global_date_idx = global_date_to_idx.reindex(events_dates).values
if pd.isna(events_global_date_idx).any():
    raise ValueError("Some event dates failed to map to the global date index -- aborting.")
events_global_date_idx = events_global_date_idx.astype(int)
print(f"Global date index built: {n_dates_total:,} unique dates with >=1 dry/wet APE")

# -----------------------------
# Open (lazily) + combine ERA5 (UNCHANGED logic). Skipped entirely if
# every hour is already cached.
# -----------------------------
uvq = None

def get_uvq():
    """Lazily builds the combined uvq dataset only the first time it's
    actually needed (i.e. the first hour with no cache hit)."""
    global uvq
    if uvq is not None:
        return uvq

    print("Loading Yizhou ERA5 (1979+)...")
    u_files = get_files("u_component_of_wind", "u_component_of_wind")
    v_files = get_files("v_component_of_wind", "v_component_of_wind")
    q_files = get_files("specific_humidity", "specific_humidity")

    uvq_yz = xr.open_mfdataset(u_files + v_files + q_files, combine="by_coords", chunks={"time": 24})
    uvq_yz = uvq_yz.sel(latitude=slice(LAT_N, LAT_S), longitude=slice(LON_W, LON_E))
    uvq_yz["time"] = uvq_yz["time"] - pd.Timedelta(hours=6)
    uvq_yz = uvq_yz.where(
        (uvq_yz.time.dt.month.isin(WARM_MONTHS)) & (uvq_yz.time.dt.year >= 1979) & (uvq_yz.time.dt.year <= 2022),
        drop=True,
    )

    print("Loading 2022-2025 ERA5...")
    u_2022_2025_path = "~/data/era5sgp/era5_ml_u_full_sgp_2022_2025"
    v_2022_2025_path = "~/data/era5sgp/era5_ml_v_full_sgp_2022_2025"
    q_2022_2025_path = "~/data/era5sgp/era5_ml_q_full_sgp_2022_2025"

    u_files_new = list_nc_files(u_2022_2025_path)
    v_files_new = list_nc_files(v_2022_2025_path)
    q_files_new = list_nc_files(q_2022_2025_path)

    uvq_new = xr.open_mfdataset(u_files_new + v_files_new + q_files_new, combine="by_coords", chunks={"time": 24})
    uvq_new = uvq_new.sel(latitude=slice(LAT_N, LAT_S), longitude=slice(LON_W, LON_E))

    if "valid_time" in uvq_new.coords and "time" not in uvq_new.coords:
        uvq_new = uvq_new.rename({"valid_time": "time"})
    if "pressure_level" in uvq_new.coords and "level" not in uvq_new.coords:
        uvq_new = uvq_new.rename({"pressure_level": "level"})

    uvq_new["time"] = uvq_new["time"] - pd.Timedelta(hours=6)
    uvq_new = uvq_new.where(
        (uvq_new.time.dt.month.isin(WARM_MONTHS)) & (uvq_new.time.dt.year >= 2022) & (uvq_new.time.dt.year <= 2025),
        drop=True,
    )
    uvq_new = uvq_new.sortby("level", ascending=True)

    print("Combining uvq...")
    common_vars = sorted(set(uvq_yz.data_vars) & set(uvq_new.data_vars))
    uvq_yz = uvq_yz[common_vars].drop_vars("expver", errors="ignore")
    uvq_new = uvq_new[common_vars].drop_vars("expver", errors="ignore")

    combined = xr.concat([uvq_yz, uvq_new], dim="time", join="exact").sortby("time")

    t = pd.Index(combined.time.values)
    dupes = t.duplicated(keep="first")
    if dupes.any():
        combined = combined.isel(time=~xr.DataArray(dupes, dims="time"))

    print("uvq ready")
    uvq = combined
    return uvq

# -----------------------------
# Main: loop LST slices ONCE, compute BOTH advection and convergence means
# + std using ONLY events, for each hour.
# -----------------------------
for time_label in time_labels:
    hour = int(time_label.replace("lst", ""))
    out_file_adv = os.path.join(save_folder_adv, f"{time_label}_advection_profile.pkl")
    out_file_conv = os.path.join(save_folder_conv, f"{time_label}_convergence_profile.pkl")
    cache_path = os.path.join(CACHE_DIR, f"{time_label}_quv_cache.npz")

    print(f"\nProcessing {time_label} -> {out_file_adv} , {out_file_conv}")

    if USE_CACHE and os.path.exists(cache_path):
        print(f"[{time_label}] Loading cached q/u/v arrays from {cache_path} ...")
        cached = np.load(cache_path, allow_pickle=False)
        q_all = cached["q"]
        u_all = cached["u"]
        v_all = cached["v"]
        lat = cached["lat"]
        lon = cached["lon"]
        p_levels = cached["p_levels"]
        ds_days = cached["ds_days"].astype("datetime64[D]")
    else:
        ds = get_uvq().sel(time=get_uvq().time.dt.hour == hour)
        ds = ds.isel(latitude=slice(None, None, -1))  # reverse latitude once (unchanged)

        print(f"[{time_label}] Loading q/u/v from ERA5 ...")
        sub = ds[["q", "u", "v"]].load()

        q_all = sub["q"].values  # (time, level, lat, lon)
        u_all = sub["u"].values
        v_all = sub["v"].values

        lat = sub["latitude"].values
        lon = sub["longitude"].values
        p_levels = sub["level"].values * 100.0  # Pa
        ds_days = sub["time"].values.astype("datetime64[D]")

        if USE_CACHE:
            print(f"[{time_label}] Caching arrays -> {cache_path}")
            np.savez(
                cache_path,
                q=q_all, u=u_all, v=v_all,
                lat=lat, lon=lon, p_levels=p_levels,
                ds_days=ds_days.astype("datetime64[D]").astype(str),
            )

    check_grid_spacing(np.radians(lat), "latitude")
    check_grid_spacing(np.radians(lon), "longitude")

    lat_rad_full = np.radians(lat)
    lon_rad_full = np.radians(lon)
    delta_phi_full = np.diff(lat_rad_full)
    delta_lambda_full = np.diff(lon_rad_full)

    day_to_idx_series = pd.Series(np.arange(len(ds_days)), index=pd.Index(ds_days))
    if day_to_idx_series.index.duplicated().any():
        raise ValueError(f"[{time_label}] duplicate days found in ds_days -- aborting.")

    time_idx_arr = day_to_idx_series.reindex(events_dates).values
    missing_mask = pd.isna(time_idx_arr)
    time_idx_arr = np.where(missing_mask, -1, time_idx_arr).astype(int)

    ilat_arr = nearest_index_vectorized(lat, events_lat)
    ilon_arr = nearest_index_vectorized(lon, events_lon)

    bad_stencil_mask = (
        (ilat_arr < 1) | (ilat_arr > len(lat) - 2) |
        (ilon_arr < 1) | (ilon_arr > len(lon) - 2)
    )

    valid_mask = (~missing_mask) & (~bad_stencil_mask)
    valid_idx = np.where(valid_mask)[0]

    missing = int(missing_mask.sum())
    bad_stencil = int(bad_stencil_mask[~missing_mask].sum())
    n_valid = len(valid_idx)

    print(f"[{time_label}] {n_valid}/{n_events_total} events valid | missing={missing} | bad_stencil={bad_stencil}")

    nlev = q_all.shape[1]
    zonal_adv_all = np.full((n_valid, nlev), np.nan, dtype=float)
    merid_adv_all = np.full((n_valid, nlev), np.nan, dtype=float)
    zonal_conv_all = np.full((n_valid, nlev), np.nan, dtype=float)
    merid_conv_all = np.full((n_valid, nlev), np.nan, dtype=float)

    t_start_lst = time.time()
    n_chunks = int(np.ceil(n_valid / CHUNK_SIZE)) if n_valid > 0 else 0
    row_offsets = np.array([-1, 0, 1])
    col_offsets = np.array([-1, 0, 1])
    lev_idx = np.arange(nlev)

    for c in range(n_chunks):
        c_lo = c * CHUNK_SIZE
        c_hi = min((c + 1) * CHUNK_SIZE, n_valid)
        chunk_idx = valid_idx[c_lo:c_hi]

        te = time_idx_arr[chunk_idx]
        ie = ilat_arr[chunk_idx]
        je = ilon_arr[chunk_idx]

        te_b = te[:, None, None, None]
        ke_b = lev_idx[None, :, None, None]
        re_b = ie[:, None, None, None] + row_offsets[None, None, :, None]
        ce_b = je[:, None, None, None] + col_offsets[None, None, None, :]

        q_mini = q_all[te_b, ke_b, re_b, ce_b]  # (chunk, nlev, 3, 3)
        u_mini = u_all[te_b, ke_b, re_b, ce_b]
        v_mini = v_all[te_b, ke_b, re_b, ce_b]

        cos_lat_center = np.cos(np.radians(lat[ie]))
        cos_lat_rows = np.cos(np.radians(lat[ie[:, None] + row_offsets[None, :]]))  # (chunk, 3)
        delta_phi_chunk = delta_phi_full[ie - 1]
        delta_lambda_chunk = delta_lambda_full[je - 1]

        zonal_adv, merid_adv = calculate_horizontal_advection_vectorized(
            u_mini, v_mini, q_mini, cos_lat_center, delta_phi_chunk, delta_lambda_chunk
        )
        zonal_conv, merid_conv = calculate_horizontal_convergence_vectorized(
            u_mini, v_mini, q_mini, cos_lat_rows, delta_phi_chunk, delta_lambda_chunk
        )

        avg_sp_chunk = events_sp[chunk_idx]
        below_surface = p_levels[None, :] > avg_sp_chunk[:, None]
        zonal_adv = np.where(below_surface, np.nan, zonal_adv)
        merid_adv = np.where(below_surface, np.nan, merid_adv)
        zonal_conv = np.where(below_surface, np.nan, zonal_conv)
        merid_conv = np.where(below_surface, np.nan, merid_conv)

        zonal_adv_all[c_lo:c_hi] = zonal_adv
        merid_adv_all[c_lo:c_hi] = merid_adv
        zonal_conv_all[c_lo:c_hi] = zonal_conv
        merid_conv_all[c_lo:c_hi] = merid_conv

        if (c + 1) % PROGRESS_EVERY_CHUNK == 0 or (c + 1) == n_chunks:
            elapsed = time.time() - t_start_lst
            print(f"[{time_label}] chunk {c + 1}/{n_chunks} done | {elapsed:.1f}s elapsed")

    is_dry_valid = events_is_dry[valid_idx]
    is_wet_valid = events_is_wet[valid_idx]
    date_idx_valid = events_global_date_idx[valid_idx]

    t_end_lst = time.time()
    total_min = (t_end_lst - t_start_lst) / 60
    print(f"[{time_label}] Finished events in {total_min:.2f} min | missing={missing} | bad_stencil={bad_stencil}")
    print(f"[{time_label}] dry n={int(is_dry_valid.sum())} wet n={int(is_wet_valid.sum())}")

    # --- Per-date sum/count arrays (for block-bootstrap CIs downstream on
    # the vertically-integrated Figure 2 budget terms -- NOT used by the
    # mean/std below, which are computed the same way as before). One
    # (n_dates_total, nlev) sum + count array per variable per category.
    date_agg = {}
    for cat_name, cat_mask in [("dry", is_dry_valid), ("wet", is_wet_valid)]:
        cat_date_idx = date_idx_valid[cat_mask]
        date_agg[cat_name] = {
            "zonal_adv":   scatter_to_dates(zonal_adv_all[cat_mask],   cat_date_idx, n_dates_total, nlev),
            "merid_adv":   scatter_to_dates(merid_adv_all[cat_mask],   cat_date_idx, n_dates_total, nlev),
            "zonal_conv":  scatter_to_dates(zonal_conv_all[cat_mask],  cat_date_idx, n_dates_total, nlev),
            "merid_conv":  scatter_to_dates(merid_conv_all[cat_mask],  cat_date_idx, n_dates_total, nlev),
        }

    # [check] summed counts (at the surface-most level, least likely to be
    # masked) should be close to the category's total n -- a large gap
    # would mean the scatter lost or double-counted events.
    for cat_name, cat_mask in [("dry", is_dry_valid), ("wet", is_wet_valid)]:
        n_cat = int(cat_mask.sum())
        n_scattered_lowest_level = int(date_agg[cat_name]["zonal_adv"][1][:, 0].sum())
        if abs(n_scattered_lowest_level - n_cat) > 0:
            print(f"  [WARNING] [{time_label}] {cat_name}: scattered count at lowest level "
                  f"({n_scattered_lowest_level:,}) does not match category n ({n_cat:,}) -- "
                  f"expected if some events are masked below-surface even at the lowest level, "
                  f"but investigate if this gap looks larger than that.")

    date_agg_meta = {
        "unique_event_dates": unique_event_dates,
        "n_dates_total": n_dates_total,
        "note": "sum/count arrays are (n_dates_total, nlev); count excludes below-surface-masked NaNs per level.",
    }

    # --- Advection payload ---
    dry_zonal_mean, dry_merid_mean, dry_zonal_std, dry_merid_std = mean_std_or_nan(
        zonal_adv_all[is_dry_valid], merid_adv_all[is_dry_valid], p_levels
    )
    wet_zonal_mean, wet_merid_mean, wet_zonal_std, wet_merid_std = mean_std_or_nan(
        zonal_adv_all[is_wet_valid], merid_adv_all[is_wet_valid], p_levels
    )
    payload_adv = {
        "zonal": {
            "mean": {"dry": dry_zonal_mean, "wet": wet_zonal_mean},
            "std":  {"dry": dry_zonal_std,  "wet": wet_zonal_std},
        },
        "meridional": {
            "mean": {"dry": dry_merid_mean, "wet": wet_merid_mean},
            "std":  {"dry": dry_merid_std,  "wet": wet_merid_std},
        },
        "date_agg": {
            "zonal":      {cat: date_agg[cat]["zonal_adv"] for cat in ("dry", "wet")},
            "meridional": {cat: date_agg[cat]["merid_adv"] for cat in ("dry", "wet")},
            **date_agg_meta,
        },
        "meta": {
            "time_label": time_label,
            "hour_lst": hour,
            "pressure_pa": p_levels,
            "units": "1/day",
            "n_samples": {"dry": int(is_dry_valid.sum()), "wet": int(is_wet_valid.sum())},
        },
    }
    with open(out_file_adv, "wb") as f:
        pickle.dump(payload_adv, f)
    print(f"[{time_label}] Saved -> {out_file_adv}")

    # --- Convergence payload ---
    dry_zonal_mean, dry_merid_mean, dry_zonal_std, dry_merid_std = mean_std_or_nan(
        zonal_conv_all[is_dry_valid], merid_conv_all[is_dry_valid], p_levels
    )
    wet_zonal_mean, wet_merid_mean, wet_zonal_std, wet_merid_std = mean_std_or_nan(
        zonal_conv_all[is_wet_valid], merid_conv_all[is_wet_valid], p_levels
    )
    payload_conv = {
        "zonal": {
            "mean": {"dry": dry_zonal_mean, "wet": wet_zonal_mean},
            "std":  {"dry": dry_zonal_std,  "wet": wet_zonal_std},
        },
        "meridional": {
            "mean": {"dry": dry_merid_mean, "wet": wet_merid_mean},
            "std":  {"dry": dry_merid_std,  "wet": wet_merid_std},
        },
        "date_agg": {
            "zonal":      {cat: date_agg[cat]["zonal_conv"] for cat in ("dry", "wet")},
            "meridional": {cat: date_agg[cat]["merid_conv"] for cat in ("dry", "wet")},
            **date_agg_meta,
        },
        "meta": {
            "time_label": time_label,
            "hour_lst": hour,
            "pressure_pa": p_levels,
            "units": "1/day",
            "n_samples": {"dry": int(is_dry_valid.sum()), "wet": int(is_wet_valid.sum())},
        },
    }
    with open(out_file_conv, "wb") as f:
        pickle.dump(payload_conv, f)
    print(f"[{time_label}] Saved -> {out_file_conv}")

t_script_end = time.time()
print(f"\nTotal runtime: {(t_script_end - t_script_start)/60:.1f} min")
print("All time slices processed and saved (both advection and convergence).")