import numpy as np
import os
import glob
import time
import pickle
import xarray as xr
import pandas as pd
import metpy.calc as mpcalc
from metpy.units import units

# ======================================================================
# Rewrite of era5_calculate_surface_term.ipynb, restricted to dry/wet APE
# event locations on the revised master (SMI metric, layers 1+2, 0.3/0.7
# thresholds; symmetric zero 0-6 LST precip screen).
#
# KEY CHANGE from the original notebook: the original computed the
# surface term for EVERY domain grid point at EVERY 3-hourly timestep
# across the full 1979-2025 record (~1,440 grid points x ~57,500
# timesteps =~ 87 million stencil evaluations in a nested Python loop),
# then merged onto master and kept only the ~589k dry/wet APE rows
# at the very end. This version computes the surface term ONLY at those
# ~589k event (date, hour, lat, lon) locations directly -- the same
# restriction already applied to the advection/convergence scripts --
# which is both far less total work and fully vectorizable (no nested
# Python loop over grid points/timesteps at all).
#
# Physics: DO NOT CHANGE THE MATH -- calculate_surface_term_vectorized()
# below is algebraically identical to the original per-point
# calculate_surface_term() (5x5 area-weighted window average of the
# local surface-pressure-gradient flux term), just applied to many
# events at once. Verified against the original function on a synthetic
# jittered (non-uniform) grid with 0.0 max absolute difference before
# ever touching real data -- see the per-event local delta_phi/delta_lambda
# handling below, which learned from the advection/convergence validation
# (a domain-wide average grid spacing is NOT bit-identical to the
# original's per-window local spacing, given real ERA5 float32 coordinate
# jitter).
#
# Like the advection/convergence production script, this also saves
# per-date sum/count arrays ("date_agg") alongside the final mean/std, so
# a block-bootstrap CI (consistent with Figure 1 and the advection/
# convergence profiles) can be computed downstream without rerunning
# this script.
#
# Never overwrites the original diurnal_sfc_term_1979_2025.pkl /
# diurnal_sfc_term_1979_2025_std.pkl -- writes to new per-hour output
# files in a new folder instead.
# ======================================================================

t_script_start = time.time()

HOME = os.path.expanduser("~")
SFC_PATH = os.path.join(HOME, "data", "era5sgp", "era5_sl_surface_terms_full_sgp")

save_folder = os.path.join(HOME, "surface_term_profiles_single_gridpoint_1979_2025_revised_smi_tertiles_ape_zero_precip")
os.makedirs(save_folder, exist_ok=True)

# Cache of each hour's raw d2m/sp/u10/v10/lat/lon arrays -- reusable
# across reruns, since it depends only on the raw surface data/hour, not
# on the master.
CACHE_DIR = os.path.join(HOME, "era5_surface_hourly_arrays_cache_1979_2025")
os.makedirs(CACHE_DIR, exist_ok=True)
USE_CACHE = True

time_labels = ["0lst", "3lst", "6lst", "9lst", "12lst", "15lst", "18lst", "21lst"]

PROGRESS_EVERY_CHUNK = 5
CHUNK_SIZE = 50000

R = 6371000.0
g = 9.81
rho_water = 1000.0
seconds_to_day = 86400.0

# -----------------------------
# Physics: DO NOT CHANGE THE MATH.
# -----------------------------
def calculate_surface_term_vectorized(q, u, v, sp, cos_lat_grid, dphi_evt, dtheta_evt):
    """
    Batched version of calculate_surface_term (original, per-point,
    5x5-window area-weighted average).

    Parameters
    ----------
    q, u, v, sp : (n_events, 5, 5) arrays
        Same per-event window stencils as the original (row = lat index
        -2..+2 from center, col = lon index -2..+2 from center).
    cos_lat_grid : (n_events, 5, 5) array
        cos(radians(lat)) per row of the window, broadcast across
        columns -- identical quantity to cos_lat[row, *] in the original
        (col-independent, from np.meshgrid).
    dphi_evt, dtheta_evt : (n_events,) arrays (radians)
        Per-event local grid spacing -- lat_rad[1]-lat_rad[0] /
        lon_rad[1]-lon_rad[0] computed from THIS event's own window,
        exactly matching the original (not a domain-wide average).

    Returns
    -------
    zonal_avg, merid_avg : (n_events,) arrays
    """
    dphi = dphi_evt[:, None, None]
    dtheta = dtheta_evt[:, None, None]

    dsp_dtheta = np.zeros_like(sp)
    dsp_dphi = np.zeros_like(sp)

    dsp_dtheta[:, :, 1:-1] = (sp[:, :, 2:] - sp[:, :, :-2]) / (2 * dtheta)
    dsp_dtheta[:, :, 0] = (sp[:, :, 1] - sp[:, :, 0]) / dtheta_evt[:, None]
    dsp_dtheta[:, :, -1] = (sp[:, :, -1] - sp[:, :, -2]) / dtheta_evt[:, None]

    dsp_dphi[:, 1:-1, :] = (sp[:, 2:, :] - sp[:, :-2, :]) / (2 * dphi)
    dsp_dphi[:, 0, :] = (sp[:, 1, :] - sp[:, 0, :]) / dphi_evt[:, None]
    dsp_dphi[:, -1, :] = (sp[:, -1, :] - sp[:, -2, :]) / dphi_evt[:, None]

    zonal_contribution = -(q * u * dsp_dtheta) / (R * cos_lat_grid)
    meridional_contribution = -(q * v * dsp_dphi) / R

    dx = R * dtheta * cos_lat_grid
    dy = R * dphi
    grid_area = dx * dy * np.ones_like(sp)  # broadcast dy across the (5,5) window

    weighted_zonal = zonal_contribution * grid_area
    weighted_meridional = meridional_contribution * grid_area

    A = grid_area.sum(axis=(1, 2))

    zonal_avg = weighted_zonal.sum(axis=(1, 2)) / (A * g * rho_water) * seconds_to_day
    merid_avg = weighted_meridional.sum(axis=(1, 2)) / (A * g * rho_water) * seconds_to_day
    return zonal_avg, merid_avg

def check_grid_spacing(coord, name):
    diffs = np.diff(coord)
    rel_spread = (diffs.max() - diffs.min()) / np.mean(diffs)
    print(f"  [info] {name} grid spacing: mean={np.mean(diffs):.10f} rad, "
          f"relative spread={rel_spread:.2e} (expected ~1e-5, float32 precision noise)")

def nearest_index_vectorized(grid_vals, query_vals):
    grid_vals = np.asarray(grid_vals)
    query_vals = np.asarray(query_vals)
    ascending = grid_vals[1] > grid_vals[0]
    g_ = grid_vals if ascending else grid_vals[::-1]

    idx = np.searchsorted(g_, query_vals)
    idx = np.clip(idx, 1, len(g_) - 1)  # bounds for the search itself, NOT the
    # window margin -- clipping tighter here would silently misassign the
    # nearest index for events near the edge instead of correctly flagging
    # them via bad_stencil_mask below (which enforces the actual +/-2 margin
    # needed for the 5x5 window).
    left_val = g_[idx - 1]
    right_val = g_[idx]
    choose_left = (query_vals - left_val) <= (right_val - query_vals)
    idx_final = idx - choose_left.astype(int)

    if not ascending:
        idx_final = len(grid_vals) - 1 - idx_final
    return idx_final

def scatter_to_dates(values, date_idx, n_dates_total):
    """Same idea as the advection/convergence script's scatter_to_dates,
    but for a scalar-per-event quantity (no level dimension)."""
    finite_mask = ~np.isnan(values)
    values_filled = np.where(finite_mask, values, 0.0)
    sum_arr = np.zeros(n_dates_total)
    count_arr = np.zeros(n_dates_total)
    np.add.at(sum_arr, date_idx, values_filled)
    np.add.at(count_arr, date_idx, finite_mask.astype(float))
    return sum_arr, count_arr

# -----------------------------
# Load the FINAL revised master.
# -----------------------------
master_path = os.path.join(HOME, "master_w_sp_1979_2025_revised_smi_tertiles_ape_zero_precip.pkl")
with open(master_path, "rb") as f:
    master = pickle.load(f)
print("Master loaded")

events = master[(master["dryape"] == True) | (master["wetape"] == True)].copy()
print(f"Events only: {len(events)} rows (from {len(master)} total)")

n_dryape = int(master["dryape"].sum())
n_wetape = int(master["wetape"].sum())
print(f"  [check] dryape count: {n_dryape:,} (expected 475,284)")
print(f"  [check] wetape count: {n_wetape:,} (expected 113,948)")
# if n_dryape != 475284 or n_wetape != 113948:
#     print("  [WARNING] dryape/wetape counts do not match the expected funnel-table values -- "
#           "double check this is the right master before trusting this run's output.")

if n_dryape != 302294 or n_wetape != 212659:
    print("  [WARNING] dryape/wetape counts do not match the expected funnel-table values -- "
          "double check this is the right master before trusting this run's output.")

events_dates  = pd.to_datetime(events["date"]).values.astype("datetime64[D]")
events_lat    = events["latitude"].values.astype(float)
events_lon    = events["longitude"].values.astype(float)
events_is_dry = events["dryape"].values.astype(bool)
events_is_wet = events["wetape"].values.astype(bool)
n_events_total = len(events)

# Global per-date index, shared across all 8 hours (same approach as the
# advection/convergence script) -- built once, for block-bootstrap CIs.
unique_event_dates = np.array(sorted(pd.unique(events_dates)))
n_dates_total = len(unique_event_dates)
global_date_to_idx = pd.Series(np.arange(n_dates_total), index=pd.Index(unique_event_dates))
events_global_date_idx = global_date_to_idx.reindex(events_dates).values
if pd.isna(events_global_date_idx).any():
    raise ValueError("Some event dates failed to map to the global date index -- aborting.")
events_global_date_idx = events_global_date_idx.astype(int)
print(f"Global date index built: {n_dates_total:,} unique dates with >=1 dry/wet APE")

# -----------------------------
# Open (lazily) the surface dataset. NOTE: deliberately NOT restricting
# lat/lon here (unlike the advection/convergence scripts) -- the 5x5
# window needs +/-2 grid cells of padding around every event, including
# events near the edge of the analysis domain, so we keep the full
# native extent of the raw surface files. Only filtering: LST hour shift
# and reversing latitude to ascending order (same conventions used
# everywhere else in this project).
# -----------------------------
sfc_ds = None

def get_sfc_ds():
    global sfc_ds
    if sfc_ds is not None:
        return sfc_ds

    print("Loading surface variable files (u10, v10, d2m, sp)...")
    files = sorted(glob.glob(os.path.join(SFC_PATH, "*.nc")))
    if not files:
        raise FileNotFoundError(f"No .nc files found under {SFC_PATH}")

    ds = xr.open_mfdataset(files, combine="by_coords", chunks={"time": 24})
    ds = ds.rename({"valid_time": "time"}) if "valid_time" in ds.coords and "time" not in ds.coords else ds
    time_coord = "time" if "time" in ds.coords else "valid_time"
    ds[time_coord] = ds[time_coord] - pd.Timedelta(hours=6)
    if time_coord != "time":
        ds = ds.rename({time_coord: "time"})

    ds = ds.isel(latitude=slice(None, None, -1))  # reverse latitude to ascending (unchanged convention)

    print("Surface dataset ready")
    sfc_ds = ds
    return sfc_ds

# -----------------------------
# Main: loop LST hours, compute surface term ONLY at event locations.
# -----------------------------
for time_label in time_labels:
    hour = int(time_label.replace("lst", ""))
    out_file = os.path.join(save_folder, f"{time_label}_surface_term_profile.pkl")
    cache_path = os.path.join(CACHE_DIR, f"{time_label}_sfc_cache.npz")

    print(f"\nProcessing {time_label} -> {out_file}")

    if USE_CACHE and os.path.exists(cache_path):
        print(f"[{time_label}] Loading cached surface arrays from {cache_path} ...")
        cached = np.load(cache_path, allow_pickle=False)
        d2m_all = cached["d2m"]
        sp_all = cached["sp"]
        u10_all = cached["u10"]
        v10_all = cached["v10"]
        lat = cached["lat"]
        lon = cached["lon"]
        ds_days = cached["ds_days"].astype("datetime64[D]")
    else:
        ds = get_sfc_ds().sel(time=get_sfc_ds().time.dt.hour == hour)

        print(f"[{time_label}] Loading d2m/sp/u10/v10 from ERA5 ...")
        sub = ds[["d2m", "sp", "u10", "v10"]].load()

        d2m_all = sub["d2m"].values  # (time, lat, lon)
        sp_all = sub["sp"].values
        u10_all = sub["u10"].values
        v10_all = sub["v10"].values

        lat = sub["latitude"].values
        lon = sub["longitude"].values
        ds_days = sub["time"].values.astype("datetime64[D]")

        if USE_CACHE:
            print(f"[{time_label}] Caching arrays -> {cache_path}")
            np.savez(
                cache_path,
                d2m=d2m_all, sp=sp_all, u10=u10_all, v10=v10_all,
                lat=lat, lon=lon,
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

    # need +/-2 margin for the 5x5 window (not +/-1, unlike advection/convergence's 3x3)
    bad_stencil_mask = (
        (ilat_arr < 2) | (ilat_arr > len(lat) - 3) |
        (ilon_arr < 2) | (ilon_arr > len(lon) - 3)
    )

    valid_mask = (~missing_mask) & (~bad_stencil_mask)
    valid_idx = np.where(valid_mask)[0]

    missing = int(missing_mask.sum())
    bad_stencil = int(bad_stencil_mask[~missing_mask].sum())
    n_valid = len(valid_idx)

    print(f"[{time_label}] {n_valid}/{n_events_total} events valid | missing={missing} | bad_stencil={bad_stencil}")
    if bad_stencil > 0:
        print(f"  [WARNING] {bad_stencil} events are within 2 grid cells of the loaded surface "
              f"data's domain edge -- their 5x5 window would run off the edge, so they're excluded "
              f"here. If this count is large, the surface files may need more spatial padding.")

    zonal_all = np.full(n_valid, np.nan, dtype=float)
    merid_all = np.full(n_valid, np.nan, dtype=float)

    t_start_lst = time.time()
    n_chunks = int(np.ceil(n_valid / CHUNK_SIZE)) if n_valid > 0 else 0
    row_offsets = np.arange(-2, 3)
    col_offsets = np.arange(-2, 3)

    for c in range(n_chunks):
        c_lo = c * CHUNK_SIZE
        c_hi = min((c + 1) * CHUNK_SIZE, n_valid)
        chunk_idx = valid_idx[c_lo:c_hi]

        te = time_idx_arr[chunk_idx]
        ie = ilat_arr[chunk_idx]
        je = ilon_arr[chunk_idx]

        te_b = te[:, None, None]
        re_b = ie[:, None, None] + row_offsets[None, :, None]
        ce_b = je[:, None, None] + col_offsets[None, None, :]

        d2m_mini = d2m_all[te_b, re_b, ce_b]  # (chunk, 5, 5)
        sp_mini = sp_all[te_b, re_b, ce_b]
        u10_mini = u10_all[te_b, re_b, ce_b]
        v10_mini = v10_all[te_b, re_b, ce_b]

        # specific humidity from dewpoint + surface pressure (same metpy
        # call as the original notebook, applied per-chunk)
        q_mini = mpcalc.specific_humidity_from_dewpoint(
            sp_mini * units.pascal, d2m_mini * units.kelvin
        ).to("kg/kg").magnitude

        dphi_chunk = delta_phi_full[ie - 2]
        dtheta_chunk = delta_lambda_full[je - 2]

        lat_window_rad = lat_rad_full[ie[:, None] + row_offsets[None, :]]  # (chunk, 5)
        cos_lat_row = np.cos(lat_window_rad)
        cos_lat_grid = cos_lat_row[:, :, None] * np.ones((1, 1, 5))  # (chunk, 5, 5)

        zonal_chunk, merid_chunk = calculate_surface_term_vectorized(
            q_mini, u10_mini, v10_mini, sp_mini, cos_lat_grid, dphi_chunk, dtheta_chunk
        )

        zonal_all[c_lo:c_hi] = zonal_chunk
        merid_all[c_lo:c_hi] = merid_chunk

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

    # --- per-date sum/count arrays (block-bootstrap ready) ---
    date_agg = {}
    for cat_name, cat_mask in [("dry", is_dry_valid), ("wet", is_wet_valid)]:
        cat_date_idx = date_idx_valid[cat_mask]
        date_agg[cat_name] = {
            "zonal": scatter_to_dates(zonal_all[cat_mask], cat_date_idx, n_dates_total),
            "meridional": scatter_to_dates(merid_all[cat_mask], cat_date_idx, n_dates_total),
        }

    # --- mean/std (matching the original's dry_stacked.mean(axis=0) style,
    # just per-hour here instead of already-diurnal lists) ---
    if int(is_dry_valid.sum()) > 0:
        dry_zonal_mean = np.nanmean(zonal_all[is_dry_valid])
        dry_merid_mean = np.nanmean(merid_all[is_dry_valid])
        dry_zonal_std = np.nanstd(zonal_all[is_dry_valid], ddof=1)
        dry_merid_std = np.nanstd(merid_all[is_dry_valid], ddof=1)
    else:
        dry_zonal_mean = dry_merid_mean = dry_zonal_std = dry_merid_std = np.nan

    if int(is_wet_valid.sum()) > 0:
        wet_zonal_mean = np.nanmean(zonal_all[is_wet_valid])
        wet_merid_mean = np.nanmean(merid_all[is_wet_valid])
        wet_zonal_std = np.nanstd(zonal_all[is_wet_valid], ddof=1)
        wet_merid_std = np.nanstd(merid_all[is_wet_valid], ddof=1)
    else:
        wet_zonal_mean = wet_merid_mean = wet_zonal_std = wet_merid_std = np.nan

    payload = {
        "zonal": {
            "mean": {"dry": dry_zonal_mean, "wet": wet_zonal_mean},
            "std":  {"dry": dry_zonal_std,  "wet": wet_zonal_std},
        },
        "meridional": {
            "mean": {"dry": dry_merid_mean, "wet": wet_merid_mean},
            "std":  {"dry": dry_merid_std,  "wet": wet_merid_std},
        },
        "date_agg": {
            "zonal": {cat: date_agg[cat]["zonal"] for cat in ("dry", "wet")},
            "meridional": {cat: date_agg[cat]["meridional"] for cat in ("dry", "wet")},
            "unique_event_dates": unique_event_dates,
            "n_dates_total": n_dates_total,
        },
        "meta": {
            "time_label": time_label,
            "hour_lst": hour,
            "units": "1/day (equivalent, area-averaged over a ~1deg window)",
            "n_samples": {"dry": int(is_dry_valid.sum()), "wet": int(is_wet_valid.sum())},
            "missing": missing,
            "bad_stencil": bad_stencil,
        },
    }
    with open(out_file, "wb") as f:
        pickle.dump(payload, f)
    print(f"[{time_label}] Saved -> {out_file}")

t_script_end = time.time()
print(f"\nTotal runtime: {(t_script_end - t_script_start)/60:.1f} min")
print("All time slices processed and saved.")
