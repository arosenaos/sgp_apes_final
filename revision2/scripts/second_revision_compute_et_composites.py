import os
import glob
import pickle
import numpy as np
import pandas as pd
import xarray as xr

# ======================================================================
# SECOND REVISION: identical to compute_et_composites.py (MODE="production"),
# except MASTER_PATH points at the regional (5x5 neighborhood, >=70% same
# coupling regime) master, and all outputs go to et_revised_regional5x5_70/
# with regional5x5_70 in their file names. Refuses to run if that output
# folder already contains files.
#
# ET (evapotranspiration) term for the moisture budget figure.
#
# Mirrors era5_et.ipynb exactly (same raw source, same UTC->LST shift,
# same sign/unit convention), parameterized by master so the SAME script
# runs in VALIDATION mode (old FWI master, compared against the already-
# trusted et_composites_1979_2025.pkl / _std.pkl) and then in PRODUCTION
# mode (new SMI/zero-precip master) once validated -- same pattern as
# compute_qw_vertical_flux.py.
#
# SPEEDUP vs. the original notebook: the original converts the ENTIRE
# multi-decade, all-months (minus April) ET dataset to a flat dataframe
# via `.to_dataframe()` before ever touching the master. Since the final
# merge with master is an INNER join restricted to actual APE event
# dates (May-Sept only, by construction of dryape/wetape), any month
# outside MJJAS is guaranteed to be dropped anyway. Pre-filtering to
# WARM_MONTHS before `.to_dataframe()` therefore cannot change the final
# composite (validated below), while cutting the amount of data run
# through the expensive dataframe conversion by roughly half.
#
# PRODUCTION mode also builds a block-bootstrap 95% CI (per the standing
# "block bootstrap for all CIs going forward" requirement), using the
# same per-date sum/count + non-overlapping within-year block resampling
# methodology as precip_block_bootstrap.py / time_tendency_block_bootstrap.py.
# ET's raw hourly array can contain NaNs (original notebook uses nanmean/
# nanstd), so the per-date arrays here track non-NaN sums/counts per
# hour-of-day slot, not a flat per-date count.
# ======================================================================

MODE = "production"  # "validate" or "production"
assert MODE in ("validate", "production")

HOME = os.path.expanduser("~")
ET_RAW_PATH = os.path.join(HOME, "data", "era5sgp", "era5_sl_ET")
WARM_MONTHS = [5, 6, 7, 8, 9]

BLOCK_LENGTH_DAYS = 6
N_BOOT = 1000
RANDOM_SEED = 0
N_HOURS = 24
ET_SCALE = -1 * 1000 * 24  # sign flip (ERA5 e: negative=upward) + m->mm + hr->day, matches the notebook exactly

if MODE == "validate":
    MASTER_PATH = os.path.join(HOME, "master_1979_2025.pkl")
    OUT_DIR = os.path.join(HOME, "sensitivity_analyses", "et_validation")
else:
    MASTER_PATH = os.path.join(HOME, "master_w_sp_1979_2025_revised_smi_ape_zero_precip_regional5x5_70.pkl")
    OUT_DIR = os.path.join(HOME, "sensitivity_analyses", "et_revised_regional5x5_70")
os.makedirs(OUT_DIR, exist_ok=True)

if os.listdir(OUT_DIR):
    raise FileExistsError(f"{OUT_DIR} already contains files -- rename or delete it first.")


def check_duplicates(df, subset, name):
    n_dupes = int(df.duplicated(subset=subset).sum())
    if n_dupes > 0:
        raise ValueError(f"{name}: {n_dupes} duplicate rows on {subset} -- aborting.")
    print(f"  [check] {name}: no duplicates on {subset} ({len(df)} rows)")


# ----------------------------------------------------------------------
# 1. Load raw ET, apply UTC->LST shift, restrict to warm months.
# ----------------------------------------------------------------------
print(f"Loading raw ET files from {ET_RAW_PATH} ...")
files = sorted(glob.glob(os.path.join(ET_RAW_PATH, "*.nc")))
et = xr.open_mfdataset(files, combine="by_coords")
et["valid_time"] = et["valid_time"] - pd.Timedelta(hours=6)
et = et.rename({"valid_time": "time"})

# original notebook: et.where(et['time.month'] != 4, drop=True)  (drops only April)
# here: restrict to MJJAS outright -- provably identical after the master
# merge below (inner join on APE event dates, which are MJJAS-only by
# construction), verified by the validate-mode comparison against the
# trusted et_composites_1979_2025.pkl.
et = et.where(et["time.month"].isin(WARM_MONTHS), drop=True)
print("  [info] restricted to warm months", WARM_MONTHS, "(equivalent to the notebook's "
      "'!= April' filter once merged onto MJJAS-only APE events -- confirmed by validate mode)")

print("Loading into memory (this is the expensive step)...")
et = et.load()
print("Loaded.")

# ----------------------------------------------------------------------
# 2. Build per-(date, lat, lon) hourly arrays.
# ----------------------------------------------------------------------
print("Converting to dataframe and building daily grid arrays...")
etdf = et[["e"]].to_dataframe().reset_index()
etdf["date"] = pd.to_datetime(etdf["time"]).dt.date
etdf = etdf.drop(columns=[c for c in ("number", "expver") if c in etdf.columns])

etv = etdf.groupby(["date", "latitude", "longitude"])["e"].apply(lambda x: x.values).reset_index()
etv["date"] = pd.to_datetime(etv["date"])  # back to Timestamp for the merge/block-bootstrap below
print(f"  etv: {len(etv):,} (date, lat, lon) rows")

# ----------------------------------------------------------------------
# 3. Load master, merge (inner join, same as the notebook).
# ----------------------------------------------------------------------
print(f"\nLoading master: {MASTER_PATH}")
with open(MASTER_PATH, "rb") as f:
    master = pickle.load(f)
master["date"] = pd.to_datetime(master["date"])
check_duplicates(master, ["date", "latitude", "longitude"], "master")

n_dry = int(master["dryape"].sum())
n_wet = int(master["wetape"].sum())
print(f"  dryape count: {n_dry:,}  |  wetape count: {n_wet:,}")
if MODE == "validate":
    print(f"  [check] expected (original FWI-based): 279,405 dry / 220,156 wet -- "
          + ("OK" if (n_dry == 279405 and n_wet == 220156) else "[WARNING] mismatch -- double check MASTER_PATH"))
else:
    print(f"  [check] expected (regional 5x5, 70%): 353,544 dry / 65,652 wet -- "
          + ("OK" if (n_dry == 353544 and n_wet == 65652) else "[WARNING] mismatch -- double check MASTER_PATH"))

master_with_et = master.merge(etv, on=["date", "latitude", "longitude"], how="inner")
print(f"  master_with_et: {len(master_with_et):,} rows (inner join)")

n_before_len_filter = len(master_with_et)
master_with_et = master_with_et[
    master_with_et["e"].apply(lambda x: isinstance(x, (list, np.ndarray)) and len(x) == N_HOURS)
].reset_index(drop=True)
n_dropped_malformed = n_before_len_filter - len(master_with_et)
print(f"  dropped {n_dropped_malformed:,} rows with e not a length-{N_HOURS} array "
      f"({100 * n_dropped_malformed / max(n_before_len_filter, 1):.4f}%)")

dryapes = master_with_et[master_with_et["dryape"] == True].reset_index(drop=True)
wetapes = master_with_et[master_with_et["wetape"] == True].reset_index(drop=True)
print(f"  dry n={len(dryapes):,}, wet n={len(wetapes):,} (after inner join + malformed-row drop)")

# ----------------------------------------------------------------------
# 4. Simple composite mean/std (matches the notebook exactly -- this is
#    what gets validated against the trusted pickles).
# ----------------------------------------------------------------------
dry_et_array = np.stack(dryapes["e"].values)
wet_et_array = np.stack(wetapes["e"].values)

dry_et_composite = np.nanmean(dry_et_array, axis=0) * ET_SCALE
wet_et_composite = np.nanmean(wet_et_array, axis=0) * ET_SCALE
dry_et_std = np.nanstd(dry_et_array, axis=0, ddof=1) * ET_SCALE
wet_et_std = np.nanstd(wet_et_array, axis=0, ddof=1) * ET_SCALE

print(f"\ndry ET composite (mm/day): {np.round(dry_et_composite, 4).tolist()}")
print(f"wet ET composite (mm/day): {np.round(wet_et_composite, 4).tolist()}")

# ----------------------------------------------------------------------
# 5. VALIDATE mode: compare directly against the already-trusted pickles.
# ----------------------------------------------------------------------
if MODE == "validate":
    with open(os.path.join(HOME, "et_composites_1979_2025.pkl"), "rb") as f:
        et_orig = pickle.load(f)
    with open(os.path.join(HOME, "et_composites_1979_2025_std.pkl"), "rb") as f:
        et_std_orig = pickle.load(f)

    def compare(name, mine, orig):
        mine, orig = np.asarray(mine), np.asarray(orig)
        max_abs = np.max(np.abs(mine - orig))
        status = "MATCH" if max_abs < 1e-6 else ("CLOSE" if max_abs < 0.05 else "MISMATCH -- investigate")
        print(f"\n{name}: max abs diff = {max_abs:.6f} => {status}")
        print(f"  recomputed: {np.round(mine, 4).tolist()}")
        print(f"  original:   {np.round(orig, 4).tolist()}")

    compare("dry composite", dry_et_composite, et_orig["dry"])
    compare("wet composite", wet_et_composite, et_orig["wet"])
    compare("dry std", dry_et_std, et_std_orig["dry"])
    compare("wet std", wet_et_std, et_std_orig["wet"])

# ----------------------------------------------------------------------
# 6. PRODUCTION mode only: block-bootstrap 95% CI, per-date sum/count
#    arrays (NaN-aware -- ET can have missing hourly values).
# ----------------------------------------------------------------------
if MODE == "production":
    print("\nBuilding block-bootstrap CI...")
    categories = {"dry": dryapes, "wet": wetapes}

    all_dates = pd.Series(sorted(master_with_et["date"].unique()))
    n_dates_total = len(all_dates)
    date_to_idx = {d: i for i, d in enumerate(all_dates)}
    print(f"  total unique dates: {n_dates_total}")

    date_sum_arrays = {}
    date_count_arrays = {}  # non-NaN count per hour-of-day slot, per date

    for cat_name, df_cat in categories.items():
        sum_arr = np.zeros((n_dates_total, N_HOURS))
        count_arr = np.zeros((n_dates_total, N_HOURS))
        for d, grp in df_cat.groupby("date"):
            stacked = np.stack(grp["e"].values)  # (n_events_this_date, 24)
            sum_arr[date_to_idx[d]] = np.nansum(stacked, axis=0)
            count_arr[date_to_idx[d]] = np.sum(~np.isnan(stacked), axis=0)
        date_sum_arrays[cat_name] = sum_arr
        date_count_arrays[cat_name] = count_arr

    year_of_date = all_dates.dt.year
    blocks_idx = []
    for year in sorted(year_of_date.unique()):
        idx_this_year = np.where(year_of_date.values == year)[0]
        n_full_blocks = len(idx_this_year) // BLOCK_LENGTH_DAYS
        for b in range(n_full_blocks):
            blocks_idx.append(idx_this_year[b * BLOCK_LENGTH_DAYS:(b + 1) * BLOCK_LENGTH_DAYS])
    blocks_idx_arr = np.stack(blocks_idx)
    n_blocks = blocks_idx_arr.shape[0]
    print(f"  built {n_blocks} blocks of {BLOCK_LENGTH_DAYS} consecutive days each")

    rng = np.random.default_rng(RANDOM_SEED)
    boot_means = {cat_name: np.empty((N_BOOT, N_HOURS)) for cat_name in categories}

    for rep in range(N_BOOT):
        sampled_block_ids = rng.integers(0, n_blocks, size=n_blocks)
        resampled_date_idx = blocks_idx_arr[sampled_block_ids].ravel()
        mult = np.bincount(resampled_date_idx, minlength=n_dates_total)

        for cat_name in categories:
            total_sum = mult @ date_sum_arrays[cat_name]
            total_count = mult @ date_count_arrays[cat_name]
            with np.errstate(invalid="ignore", divide="ignore"):
                boot_means[cat_name][rep] = (total_sum / total_count) * ET_SCALE

        if (rep + 1) % 200 == 0:
            print(f"  bootstrap replicate {rep + 1}/{N_BOOT} done")

    n_nan_total = sum(int(np.isnan(v).sum()) for v in boot_means.values())
    if n_nan_total > 0:
        raise ValueError(f"{n_nan_total} NaN values in bootstrap replicates -- some block/date/hour "
                          f"combination had zero non-NaN events. Investigate before trusting this run.")

    bootstrap_stats = {}
    for cat_name, reps_arr in boot_means.items():
        lo, hi = np.percentile(reps_arr, [2.5, 97.5], axis=0)
        boot_std = np.std(reps_arr, axis=0, ddof=1)
        point_mean = dry_et_composite if cat_name == "dry" else wet_et_composite
        bootstrap_stats[cat_name] = {
            "mean": point_mean, "n": len(categories[cat_name]),
            "boot_lo": lo, "boot_hi": hi, "boot_std": boot_std,
        }
        print(f"  ({cat_name}): n={len(categories[cat_name])}, mean={np.round(point_mean, 3).tolist()}")

    plot_data = {
        "hours": np.arange(N_HOURS),
        "stats": bootstrap_stats,  # {"dry"/"wet": {...}}
        "block_length_days": BLOCK_LENGTH_DAYS,
        "n_boot": N_BOOT,
        "n_blocks": n_blocks,
    }
    with open(os.path.join(OUT_DIR, "et_block_bootstrap_regional5x5_70_plotdata.pkl"), "wb") as f:
        pickle.dump(plot_data, f)
    print(f"\nSaved: {os.path.join(OUT_DIR, 'et_block_bootstrap_regional5x5_70_plotdata.pkl')}")

# ----------------------------------------------------------------------
# 7. Save (both modes) -- legacy dict format matching the original
#    notebook's et_composites_1979_2025.pkl convention, with a
#    "_revised_regional5x5_70" suffix in production mode.
# ----------------------------------------------------------------------
suffix = "" if MODE == "validate" else "_revised_regional5x5_70"
with open(os.path.join(OUT_DIR, f"et_composites_1979_2025{suffix}.pkl"), "wb") as f:
    pickle.dump({"dry": dry_et_composite, "wet": wet_et_composite}, f)
with open(os.path.join(OUT_DIR, f"et_composites_1979_2025{suffix}_std.pkl"), "wb") as f:
    pickle.dump({"dry": dry_et_std, "wet": wet_et_std}, f)

print(f"\nSaved outputs under: {OUT_DIR}")
print("Done.")