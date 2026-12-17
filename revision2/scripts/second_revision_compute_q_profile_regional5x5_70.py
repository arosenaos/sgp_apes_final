import os
import gc
import pickle
import numpy as np
import pandas as pd

# ======================================================================
# SECOND REVISION -- time-height (Hovmoller) q composites and raw
# meridional wind convergence, REGIONAL classification (Figure S[X]).
#
# Updates compute_q_profile_and_raw_wind_convergence.py:
#   1. Reads the regional master (5x5, >=70% same coupling regime).
#   2. FIXES the non-APE controls: the original script used the full
#      drycoupling / wetcoupling flags (which include the APEs themselves
#      and days with 0-6 LST precipitation). Controls are now defined as in
#      every other figure: coupling & not APE & zero 0-6 LST precip.
#   3. Removes Sep 30 and builds the 6-day blocks from the full calendar
#      (all May 1 - Sep 29 dates), as in the other figures.
#   4. One set of bootstrap resamples is shared by all categories, so the
#      APE-minus-control (and dry-minus-wet) q differences get PAIRED 95%
#      CIs for significance stippling on the anomaly panels.
#   5. Bootstrap NaNs (a level/hour with no above-ground grid-days in a
#      replicate, possible near the surface at high terrain) are reported
#      and ignored in the percentiles rather than aborting.
#
# Reuses the per-hour q/u/v caches (era5_hourly_arrays_cache_1979_2025).
# Terrain masking unchanged (levels with p > the grid-day's average_sp
# are set to NaN).
#
# Output (refuses to overwrite):
#   ~/sensitivity_analyses/q_profile_and_raw_wind_convergence_regional5x5_70/
#       q_profile_regional5x5_70_plotdata.pkl
# ======================================================================

HOME = os.path.expanduser("~")
CACHE_DIR = os.path.join(HOME, "era5_hourly_arrays_cache_1979_2025")
MASTER_PATH = os.path.join(HOME, "master_w_sp_1979_2025_revised_smi_ape_zero_precip_regional5x5_70.pkl")
OUT_DIR = os.path.join(HOME, "sensitivity_analyses", "q_profile_and_raw_wind_convergence_regional5x5_70")
PLOTDATA_PATH = os.path.join(OUT_DIR, "q_profile_regional5x5_70_plotdata.pkl")
if os.path.exists(PLOTDATA_PATH):
    raise FileExistsError(f"{PLOTDATA_PATH} already exists -- rename or delete it first.")
os.makedirs(OUT_DIR, exist_ok=True)

time_labels = ["0lst", "3lst", "6lst", "9lst", "12lst", "15lst", "18lst", "21lst"]
CHUNK_SIZE = 50000
BLOCK_LENGTH_DAYS = 6
N_BOOT = 1000
RANDOM_SEED = 0
ZERO_EPS = 1e-6
CATS = ["dry", "wet", "dryc", "wetc"]
DIFF_PAIRS = [("dry", "dryc"), ("wet", "wetc"), ("dry", "wet")]
EXPECTED = {"dry": 353544, "wet": 65652, "dryc": 2100960, "wetc": 271006}

# ----------------------------------------------------------------------
# Master and categories
# ----------------------------------------------------------------------
print(f"Loading master: {MASTER_PATH}")
master = pd.read_pickle(MASTER_PATH)
need = ["date", "latitude", "longitude", "average_sp", "APE", "dryape", "wetape", "drycoupling", "wetcoupling", "precip_0_6"]
missing = [c for c in need if c not in master.columns]
if missing:
    raise ValueError(f"master missing {missing}. Available: {list(master.columns)}")
master = master[need].copy()
master["date"] = pd.to_datetime(master["date"]).dt.normalize()
master = master[~((master["date"].dt.month == 9) & (master["date"].dt.day == 30))].reset_index(drop=True)

CAL_DATES = pd.DatetimeIndex(np.sort(master["date"].unique()))
print(f"  rows: {len(master):,}; calendar days: {len(CAL_DATES):,}")

ape = master["APE"].astype(bool).values
zero06 = (master["precip_0_6"] <= ZERO_EPS).values
masks_all = {
    "dry": master["dryape"].astype(bool).values,
    "wet": master["wetape"].astype(bool).values,
    "dryc": master["drycoupling"].astype(bool).values & ~ape & zero06,
    "wetc": master["wetcoupling"].astype(bool).values & ~ape & zero06,
}
for cat in CATS:
    n = int(masks_all[cat].sum())
    print(f"  {cat}: {n:,}")
    if n != EXPECTED[cat]:
        raise ValueError(f"{cat} = {n:,}, expected {EXPECTED[cat]:,} (Table 1 regional) -- aborting.")

any_cat = np.zeros(len(master), dtype=bool)
for cat in CATS:
    any_cat |= masks_all[cat]
events = master[any_cat].reset_index(drop=True)
cat_masks = {cat: masks_all[cat][any_cat] for cat in CATS}
del master, masks_all
gc.collect()

events_dates = events["date"].values.astype("datetime64[D]")
events_lat = events["latitude"].values.astype(float)
events_lon = events["longitude"].values.astype(float)
events_sp = events["average_sp"].values.astype(float)
events_cal_idx = CAL_DATES.get_indexer(pd.DatetimeIndex(events["date"]))
if (events_cal_idx < 0).any():
    raise ValueError("event dates outside the calendar")
n_events_total = len(events)
n_dates_total = len(CAL_DATES)
print(f"Events (any category): {n_events_total:,}")


def nearest_index_vectorized(grid_vals, query_vals):
    grid_vals = np.asarray(grid_vals)
    query_vals = np.asarray(query_vals)
    ascending = grid_vals[1] > grid_vals[0]
    g = grid_vals if ascending else grid_vals[::-1]
    idx = np.searchsorted(g, query_vals)
    idx = np.clip(idx, 1, len(g) - 1)
    choose_left = (query_vals - g[idx - 1]) <= (g[idx] - query_vals)
    idx_final = idx - choose_left.astype(int)
    if not ascending:
        idx_final = len(grid_vals) - 1 - idx_final
    return idx_final


# ----------------------------------------------------------------------
# Per-hour extraction (unchanged from the original script)
# ----------------------------------------------------------------------
q_date_sum, q_date_count = {}, {}
wc_date_sum, wc_date_count = {}, {}
pressure_pa_ref = None
R = 6371000.0
SECONDS_TO_DAY = 86400.0

for time_label in time_labels:
    cache_path = os.path.join(CACHE_DIR, f"{time_label}_quv_cache.npz")
    if not os.path.exists(cache_path):
        raise FileNotFoundError(f"{cache_path} not found.")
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
    elif not np.allclose(p_levels, pressure_pa_ref):
        raise ValueError(f"{time_label}: pressure levels differ from other hours")
    nlev = q_all.shape[1]

    day_to_idx = pd.Series(np.arange(len(ds_days)), index=pd.Index(ds_days))
    if day_to_idx.index.duplicated().any():
        raise ValueError(f"[{time_label}] duplicate days in ds_days")
    time_idx_arr = day_to_idx.reindex(events_dates).values
    missing_mask = pd.isna(time_idx_arr)
    time_idx_arr = np.where(missing_mask, -1, time_idx_arr).astype(int)

    ilat_arr = nearest_index_vectorized(lat, events_lat)
    ilon_arr = nearest_index_vectorized(lon, events_lon)
    bad_stencil = (ilat_arr < 1) | (ilat_arr > len(lat) - 2) | (ilon_arr < 1) | (ilon_arr > len(lon) - 2)
    valid_idx = np.where(~missing_mask & ~bad_stencil)[0]
    n_valid = len(valid_idx)
    print(f"  {n_valid}/{n_events_total} valid | missing={int(missing_mask.sum())} | bad_stencil={int(bad_stencil[~missing_mask].sum())}")

    q_profile_all = np.full((n_valid, nlev), np.nan)
    wind_conv_all = np.full((n_valid, nlev), np.nan)
    delta_phi_full = np.diff(np.radians(lat))
    row_offsets = np.array([-1, 0, 1])
    lev_idx = np.arange(nlev)

    n_chunks = int(np.ceil(n_valid / CHUNK_SIZE)) if n_valid > 0 else 0
    for c in range(n_chunks):
        c_lo, c_hi = c * CHUNK_SIZE, min((c + 1) * CHUNK_SIZE, n_valid)
        chunk_idx = valid_idx[c_lo:c_hi]
        te, ie, je = time_idx_arr[chunk_idx], ilat_arr[chunk_idx], ilon_arr[chunk_idx]
        q_center = q_all[te, :, ie, je]
        v_col = v_all[te[:, None, None], lev_idx[None, :, None], ie[:, None, None] + row_offsets[None, None, :], je[:, None, None]]
        cos_lat_rows = np.cos(np.radians(lat[ie[:, None] + row_offsets[None, :]]))
        v_cos = v_col * cos_lat_rows[:, None, :]
        dvdy = (v_cos[:, :, 2] - v_cos[:, :, 0]) / (2 * delta_phi_full[ie - 1][:, None])
        dvdy = dvdy / (R * cos_lat_rows[:, 1][:, None])
        merid_wind_conv_raw = -dvdy * SECONDS_TO_DAY
        below_surface = p_levels[None, :] > events_sp[chunk_idx][:, None]
        q_profile_all[c_lo:c_hi] = np.where(below_surface, np.nan, q_center)
        wind_conv_all[c_lo:c_hi] = np.where(below_surface, np.nan, merid_wind_conv_raw)
        if (c + 1) % 5 == 0 or (c + 1) == n_chunks:
            print(f"    chunk {c + 1}/{n_chunks} done")

    date_idx_valid = events_cal_idx[valid_idx]
    for cat in CATS:
        m = cat_masks[cat][valid_idx]
        di = date_idx_valid[m]
        for arr_all, date_sum, date_count in ((q_profile_all, q_date_sum, q_date_count), (wind_conv_all, wc_date_sum, wc_date_count)):
            arr = arr_all[m]
            ok = ~np.isnan(arr)
            s = np.zeros((n_dates_total, nlev))
            n = np.zeros((n_dates_total, nlev))
            np.add.at(s, di, np.where(ok, arr, 0.0))
            np.add.at(n, di, ok.astype(float))
            date_sum[(cat, time_label)] = s
            date_count[(cat, time_label)] = n

    del q_all, v_all, cached, q_profile_all, wind_conv_all
    gc.collect()

print(f"\nPressure levels: {sorted((pressure_pa_ref / 100.0).tolist())}")

# ----------------------------------------------------------------------
# Calendar-block bootstrap, shared resamples -> paired differences
# ----------------------------------------------------------------------
blocks = []
for y in sorted(CAL_DATES.year.unique()):
    idx = np.where(CAL_DATES.year == y)[0]
    for b in range(len(idx) // BLOCK_LENGTH_DAYS):
        blocks.append(idx[b * BLOCK_LENGTH_DAYS:(b + 1) * BLOCK_LENGTH_DAYS])
blocks = np.stack(blocks)
rng = np.random.default_rng(RANDOM_SEED)
MULTS = np.stack([np.bincount(blocks[rng.integers(0, len(blocks), size=len(blocks))].ravel(), minlength=n_dates_total) for _ in range(N_BOOT)]).astype(float)
print(f"Built {len(blocks)} calendar blocks of {BLOCK_LENGTH_DAYS} days")


def boot_reps(date_sum, date_count, key):
    with np.errstate(invalid="ignore", divide="ignore"):
        return (MULTS @ date_sum[key]) / (MULTS @ date_count[key])


def point_mean(date_sum, date_count, key):
    s, n = date_sum[key].sum(0), date_count[key].sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, s / n, np.nan)


def summarize(date_sum, date_count, label):
    stats, reps_store, n_nan = {}, {}, 0
    for key in date_sum:
        reps = boot_reps(date_sum, date_count, key)
        n_nan += int(np.isnan(reps).sum())
        lo, hi = np.nanpercentile(reps, [2.5, 97.5], axis=0)
        stats[key] = {"mean": point_mean(date_sum, date_count, key), "lo": lo, "hi": hi, "n_valid": date_count[key].sum(0)}
        reps_store[key] = reps
    if n_nan:
        print(f"  [{label}] {n_nan} NaN replicate values (levels/hours with no above-ground grid-days in a resample) -- ignored in percentiles.")
    return stats, reps_store


print("\nBootstrapping q...")
q_stats, q_reps = summarize(q_date_sum, q_date_count, "q")
print("Bootstrapping raw meridional wind convergence...")
wc_stats, _ = summarize(wc_date_sum, wc_date_count, "wind_conv_raw")

q_diff_stats = {}
for a, b in DIFF_PAIRS:
    for tl in time_labels:
        d_reps = q_reps[(a, tl)] - q_reps[(b, tl)]
        lo, hi = np.nanpercentile(d_reps, [2.5, 97.5], axis=0)
        q_diff_stats[(a, b, tl)] = {"mean": q_stats[(a, tl)]["mean"] - q_stats[(b, tl)]["mean"], "lo": lo, "hi": hi, "significant": (lo > 0) | (hi < 0)}
del q_reps

plot_data = {
    "time_labels": time_labels,
    "pressure_pa": pressure_pa_ref,
    "q_stats": q_stats,                 # {(cat, time_label): {"mean","lo","hi","n_valid"}}
    "q_diff_stats": q_diff_stats,       # {(a, b, time_label): {"mean","lo","hi","significant"}}, paired
    "wind_conv_raw_stats": wc_stats,
    "n_grid_days": {cat: int(cat_masks[cat].sum()) for cat in CATS},
    "block_length_days": BLOCK_LENGTH_DAYS,
    "n_boot": N_BOOT,
    "n_blocks": len(blocks),
    "categories": CATS,
    "classification": "regional5x5_70",
    "terrain_masked": True,
}
with open(PLOTDATA_PATH, "wb") as f:
    pickle.dump(plot_data, f)
print(f"\nSaved: {PLOTDATA_PATH}")