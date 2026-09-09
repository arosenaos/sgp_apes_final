import os
import gc
import pickle
import numpy as np
import pandas as pd

# ======================================================================
# Two related analyses in one pass, since both need the same per-event,
# per-level raw q/v extraction:
#
# 1. Hovmoller (time x pressure) composites of q for dry/wet/dry-coupling/
#    wet-coupling APEs -- directly addresses Reviewer comment (Line 181):
#    "Have the authors considered including time-height cross sections
#    (e.g., surface to 600 hPa) for each of the four categories?"
#
# 2. RAW meridional wind convergence (-dv/dy, cos-lat weighted, NOT
#    multiplied by q) -- tests whether the midday ramp-up seen in the
#    q-WEIGHTED meridional convergence term (-q dv/dy) in the MFC
#    decomposition is actually driven by the wind field itself converging
#    more through the morning, or is mostly just q growing while the
#    wind-field convergence stays roughly flat.
#
# Both are terrain-masked using each EVENT's own average_sp (per-row,
# exact -- same precision already used in the production advection/
# convergence script's below_surface = p_levels > avg_sp masking), and
# both REUSE that script's cached per-hour q/u/v arrays
# (era5_hourly_arrays_cache_1979_2025/*.npz) rather than re-opening the
# raw ERA5 archive -- this is what keeps this script fast despite
# touching all 4 categories (dryc/wetc are much larger populations than
# dry/wet APEs alone).
# ======================================================================

HOME = os.path.expanduser("~")
CACHE_DIR = os.path.join(HOME, "era5_hourly_arrays_cache_1979_2025")
MASTER_PATH = os.path.join(HOME, "master_w_sp_1979_2025_revised_smi_ape_zero_precip.pkl")
OUT_DIR = os.path.join(HOME, "sensitivity_analyses", "q_profile_and_raw_wind_convergence")
os.makedirs(OUT_DIR, exist_ok=True)
PLOTDATA_PATH = os.path.join(OUT_DIR, "q_profile_and_raw_wind_convergence_plotdata.pkl")

time_labels = ["0lst", "3lst", "6lst", "9lst", "12lst", "15lst", "18lst", "21lst"]
CHUNK_SIZE = 50000
BLOCK_LENGTH_DAYS = 6
N_BOOT = 1000
RANDOM_SEED = 0

# NOTE: confirm these are the exact column names in this master -- if the
# script errors out on missing columns below, it'll print the available
# columns so the names can be fixed quickly.
CATEGORY_COLS = {
    "dry": "dryape",
    "wet": "wetape",
    "dryc": "drycoupling",
    "wetc": "wetcoupling",
}

# ----------------------------------------------------------------------
# Load master, build the combined event list (any of the 4 categories)
# ----------------------------------------------------------------------
print(f"Loading master: {MASTER_PATH}")
master = pd.read_pickle(MASTER_PATH)
missing_cols = [c for c in CATEGORY_COLS.values() if c not in master.columns]
if missing_cols:
    raise ValueError(
        f"master is missing expected category column(s): {missing_cols}. "
        f"Available columns: {list(master.columns)}"
    )
if "average_sp" not in master.columns:
    raise ValueError("master is missing 'average_sp' -- cannot terrain-mask. Aborting.")

any_cat_mask = np.zeros(len(master), dtype=bool)
for col in CATEGORY_COLS.values():
    any_cat_mask |= (master[col] == True)
events = master[any_cat_mask].copy()
print(f"Events (any of the 4 categories): {len(events):,} rows (from {len(master):,} total)")
for name, col in CATEGORY_COLS.items():
    print(f"  {name} ({col}): {int(events[col].sum()):,}")

events["date"] = pd.to_datetime(events["date"])
events_dates = events["date"].values.astype("datetime64[D]")
events_lat = events["latitude"].values.astype(float)
events_lon = events["longitude"].values.astype(float)
events_sp = events["average_sp"].values.astype(float)
cat_masks = {name: events[col].values.astype(bool) for name, col in CATEGORY_COLS.items()}
n_events_total = len(events)

unique_event_dates = np.array(sorted(pd.unique(events_dates)))
n_dates_total = len(unique_event_dates)
global_date_to_idx = pd.Series(np.arange(n_dates_total), index=pd.Index(unique_event_dates))
events_global_date_idx = global_date_to_idx.reindex(events_dates).values
if pd.isna(events_global_date_idx).any():
    raise ValueError("Some event dates failed to map to the global date index -- aborting.")
events_global_date_idx = events_global_date_idx.astype(int)
print(f"Global date index built: {n_dates_total:,} unique dates")


def nearest_index_vectorized(grid_vals, query_vals):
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


# ----------------------------------------------------------------------
# Per-hour extraction: q at the event's own gridpoint, and raw (unweighted)
# meridional wind convergence at the same point -- both terrain-masked.
# ----------------------------------------------------------------------
q_date_sum, q_date_count = {}, {}     # {(cat, time_label): (n_dates_total, nlev) array}
wc_date_sum, wc_date_count = {}, {}   # raw meridional wind convergence
pressure_pa_ref = None

R = 6371000.0
SECONDS_TO_DAY = 86400.0

for time_label in time_labels:
    cache_path = os.path.join(CACHE_DIR, f"{time_label}_quv_cache.npz")
    if not os.path.exists(cache_path):
        raise FileNotFoundError(
            f"{cache_path} not found -- this script reuses the cache built by "
            f"era5_calculate_horizontal_advection_convergence_single_gridpoint_1979_2025_"
            f"revised_smi_ape_zero_precip.py (USE_CACHE=True); run that first so this "
            f"cache exists for every hour."
        )
    print(f"\n[{time_label}] Loading cached q/v...")
    cached = np.load(cache_path, allow_pickle=False)
    q_all = cached["q"]
    v_all = cached["v"]
    lat = cached["lat"]
    lon = cached["lon"]
    p_levels = cached["p_levels"]
    ds_days = cached["ds_days"].astype("datetime64[D]")

    if pressure_pa_ref is None:
        pressure_pa_ref = p_levels.copy()
    else:
        assert np.allclose(p_levels, pressure_pa_ref), f"{time_label}: pressure levels differ from other hours"

    nlev = q_all.shape[1]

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
    n_valid = len(valid_idx)
    print(f"  {n_valid}/{n_events_total} events valid | missing={int(missing_mask.sum())} | "
          f"bad_stencil={int(bad_stencil_mask[~missing_mask].sum())}")

    q_profile_all = np.full((n_valid, nlev), np.nan, dtype=float)
    wind_conv_all = np.full((n_valid, nlev), np.nan, dtype=float)

    lat_rad_full = np.radians(lat)
    delta_phi_full = np.diff(lat_rad_full)
    row_offsets = np.array([-1, 0, 1])
    lev_idx = np.arange(nlev)

    n_chunks = int(np.ceil(n_valid / CHUNK_SIZE)) if n_valid > 0 else 0
    for c in range(n_chunks):
        c_lo = c * CHUNK_SIZE
        c_hi = min((c + 1) * CHUNK_SIZE, n_valid)
        chunk_idx = valid_idx[c_lo:c_hi]

        te = time_idx_arr[chunk_idx]
        ie = ilat_arr[chunk_idx]
        je = ilon_arr[chunk_idx]

        te_b = te[:, None, None]
        ke_b = lev_idx[None, :, None]
        re_b = ie[:, None, None] + row_offsets[None, None, :]

        q_center = q_all[te, :, ie, je]                       # (chunk, nlev)
        v_col = v_all[te_b, ke_b, re_b, je[:, None, None]]    # (chunk, nlev, 3): rows (i-1,i,i+1), col j

        cos_lat_rows = np.cos(np.radians(lat[ie[:, None] + row_offsets[None, :]]))  # (chunk, 3)
        delta_phi_chunk = delta_phi_full[ie - 1]

        v_cos = v_col * cos_lat_rows[:, None, :]
        dvdy = (v_cos[:, :, 2] - v_cos[:, :, 0]) / (2 * delta_phi_chunk[:, None])
        cos_lat_center = cos_lat_rows[:, 1]
        dvdy = dvdy / (R * cos_lat_center[:, None])
        merid_wind_conv_raw = -dvdy * SECONDS_TO_DAY  # 1/day, NOT multiplied by q

        avg_sp_chunk = events_sp[chunk_idx]
        below_surface = p_levels[None, :] > avg_sp_chunk[:, None]
        q_center = np.where(below_surface, np.nan, q_center)
        merid_wind_conv_raw = np.where(below_surface, np.nan, merid_wind_conv_raw)

        q_profile_all[c_lo:c_hi] = q_center
        wind_conv_all[c_lo:c_hi] = merid_wind_conv_raw

        if (c + 1) % 5 == 0 or (c + 1) == n_chunks:
            print(f"    chunk {c + 1}/{n_chunks} done")

    date_idx_valid = events_global_date_idx[valid_idx]

    for cat_name in CATEGORY_COLS:
        cat_mask_valid = cat_masks[cat_name][valid_idx]
        cat_date_idx = date_idx_valid[cat_mask_valid]

        for arr_all, date_sum, date_count in (
            (q_profile_all, q_date_sum, q_date_count),
            (wind_conv_all, wc_date_sum, wc_date_count),
        ):
            arr_cat = arr_all[cat_mask_valid]
            finite_mask = ~np.isnan(arr_cat)
            arr_filled = np.where(finite_mask, arr_cat, 0.0)
            sum_arr = np.zeros((n_dates_total, nlev))
            count_arr = np.zeros((n_dates_total, nlev))
            np.add.at(sum_arr, cat_date_idx, arr_filled)
            np.add.at(count_arr, cat_date_idx, finite_mask.astype(float))
            date_sum[(cat_name, time_label)] = sum_arr
            date_count[(cat_name, time_label)] = count_arr

    del q_all, v_all, cached, q_profile_all, wind_conv_all
    gc.collect()

print(f"\nPressure levels ({len(pressure_pa_ref)}): {sorted((pressure_pa_ref / 100.0).tolist())}")

# ----------------------------------------------------------------------
# Block bootstrap (same methodology as everywhere else in this project:
# non-overlapping 6-day blocks built within each year, 1000 replicates,
# seed 0, 95% percentile CI) -- run separately for q and for the raw
# wind convergence term.
# ----------------------------------------------------------------------
dates_series = pd.Series(unique_event_dates)
year_of_date = dates_series.dt.year
blocks_idx = []
for year in sorted(year_of_date.unique()):
    idx_this_year = np.where(year_of_date.values == year)[0]
    n_full_blocks = len(idx_this_year) // BLOCK_LENGTH_DAYS
    for b in range(n_full_blocks):
        blocks_idx.append(idx_this_year[b * BLOCK_LENGTH_DAYS:(b + 1) * BLOCK_LENGTH_DAYS])
blocks_idx_arr = np.stack(blocks_idx)
n_blocks = blocks_idx_arr.shape[0]
print(f"Built {n_blocks} blocks of {BLOCK_LENGTH_DAYS} consecutive days each")


def bootstrap_stats(date_sum_dict, date_count_dict, keys, label):
    point_means = {}
    for key in keys:
        s = date_sum_dict[key].sum(axis=0)
        c = date_count_dict[key].sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            point_means[key] = np.where(c > 0, s / c, np.nan)

    rng = np.random.default_rng(RANDOM_SEED)
    nlev_local = date_sum_dict[keys[0]].shape[1]
    boot_means = {key: np.empty((N_BOOT, nlev_local)) for key in keys}
    for rep in range(N_BOOT):
        sampled_block_ids = rng.integers(0, n_blocks, size=n_blocks)
        resampled_date_idx = blocks_idx_arr[sampled_block_ids].ravel()
        mult = np.bincount(resampled_date_idx, minlength=n_dates_total)
        for key in keys:
            total_sum = mult @ date_sum_dict[key]
            total_count = mult @ date_count_dict[key]
            with np.errstate(invalid="ignore", divide="ignore"):
                boot_means[key][rep] = total_sum / total_count
        if (rep + 1) % 200 == 0:
            print(f"    [{label}] bootstrap replicate {rep + 1}/{N_BOOT} done")

    n_nan = sum(int(np.isnan(v).sum()) for v in boot_means.values())
    if n_nan > 0:
        raise ValueError(f"[{label}] {n_nan} NaN values across bootstrap replicates -- aborting.")

    stats = {}
    for key in keys:
        lo, hi = np.percentile(boot_means[key], [2.5, 97.5], axis=0)
        stats[key] = {"mean": point_means[key], "lo": lo, "hi": hi}
    return stats


q_keys = list(q_date_sum.keys())
wc_keys = list(wc_date_sum.keys())

print("\nBootstrapping q profiles...")
q_stats = bootstrap_stats(q_date_sum, q_date_count, q_keys, "q")
print("Bootstrapping raw meridional wind convergence...")
wc_stats = bootstrap_stats(wc_date_sum, wc_date_count, wc_keys, "wind_conv_raw")

plot_data = {
    "time_labels": time_labels,
    "pressure_pa": pressure_pa_ref,
    "q_stats": q_stats,          # {(cat, time_label): {"mean","lo","hi"}}, per-level arrays
    "wind_conv_raw_stats": wc_stats,
    "block_length_days": BLOCK_LENGTH_DAYS,
    "n_boot": N_BOOT,
    "n_blocks": n_blocks,
    "categories": list(CATEGORY_COLS.keys()),
    "terrain_masked": True,
}
with open(PLOTDATA_PATH, "wb") as f:
    pickle.dump(plot_data, f)
print(f"\nSaved: {PLOTDATA_PATH}")
