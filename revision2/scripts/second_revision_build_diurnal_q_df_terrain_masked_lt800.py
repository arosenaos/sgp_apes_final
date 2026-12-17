import os
import gc
import glob
import numpy as np
import pandas as pd

# ======================================================================
# SECOND REVISION -- LT LAYER CORRECTION (lt800).
#
# Identical to build_diurnal_q_df_terrain_masked.py except:
#   1. reads the LT-corrected integration output from
#      second_revision_era5_time_tendency_script_fast_terrain_masked_lt800.py
#      (all_layers_df_1979_2025_FAST_terrain_masked_lt800[.pkl | _parts]),
#      in which the LT is integrated over 800-600 hPa (previously 775-600);
#   2. writes diurnal_q_df_terrain_masked_lt800.pkl (never touches the
#      existing cache; refuses to overwrite);
#   3. frees the large intermediate tables before the final steps and
#      computes the NaN summary from the arrays directly (the production
#      version's summary re-stacked every column and ran out of memory in
#      the surface-based test).
# The BL and column values are unchanged from the existing cache.
#
# --- original header ---
# Rebuilds diurnal_q_df from the terrain-masked all_layers_df, mirroring
# the reshape + dq/dt-derivative logic in sm_sensitivity_pipeline.py's
# Step 1b. NaN (fully below-ground windows) propagates through the
# reshape and np.gradient; spot-checks use NaN-aware equality.
# ======================================================================

HOME = os.path.expanduser("~")
CACHE_DIR = os.path.join(HOME, "sensitivity_analysis_cache")
os.makedirs(CACHE_DIR, exist_ok=True)

ALL_LAYERS_DF_PATH = os.path.join(HOME, "all_layers_df_1979_2025_FAST_terrain_masked_lt800.pkl")
ALL_LAYERS_DF_PARTS_DIR = os.path.join(HOME, "all_layers_df_1979_2025_FAST_terrain_masked_lt800_parts")
OUT_PATH = os.path.join(CACHE_DIR, "diurnal_q_df_terrain_masked_lt800.pkl")
if os.path.exists(OUT_PATH):
    raise FileExistsError(f"{OUT_PATH} already exists -- rename or delete it first.")


def diurnal_derivative(q_list):
    q_array = np.array(q_list, dtype=float)
    dt_hours = 3
    dq_dt = np.gradient(q_array, dt_hours)  # mm/hour (NaN in -> NaN out)
    return list(dq_dt * 24)  # mm/day


# ----------------------------------------------------------------------
# Load the LT-corrected all_layers_df
# ----------------------------------------------------------------------
if os.path.exists(ALL_LAYERS_DF_PATH):
    print(f"Loading {ALL_LAYERS_DF_PATH}")
    all_layers_df = pd.read_pickle(ALL_LAYERS_DF_PATH)
elif os.path.isdir(ALL_LAYERS_DF_PARTS_DIR):
    print(f"Loading parts from {ALL_LAYERS_DF_PARTS_DIR}")
    part_paths = sorted(glob.glob(os.path.join(ALL_LAYERS_DF_PARTS_DIR, "*.pkl")))
    all_layers_df = pd.concat([pd.read_pickle(p) for p in part_paths], ignore_index=True)
else:
    raise FileNotFoundError(
        f"Neither {ALL_LAYERS_DF_PATH} nor {ALL_LAYERS_DF_PARTS_DIR} found -- "
        "run second_revision_era5_time_tendency_script_fast_terrain_masked_lt800.py first."
    )
print(f"all_layers_df shape: {all_layers_df.shape}")
print(f"  [info] NaN counts (expected from terrain masking): int_q={int(all_layers_df['int_q'].isna().sum()):,}, "
      f"bl_int_q={int(all_layers_df['bl_int_q'].isna().sum()):,}, "
      f"lt_int_q={int(all_layers_df['lt_int_q'].isna().sum()):,} (of {len(all_layers_df):,} rows)")

# ----------------------------------------------------------------------
# Reshape into diurnal arrays (fast path, NaN-aware spot-checks)
# ----------------------------------------------------------------------
group_sizes = all_layers_df.groupby(["date", "lat", "lon"]).size()
n_unique_sizes = group_sizes.nunique()
print(f"  [check] distinct group sizes found: {n_unique_sizes} (expect 1 for the fast path to be valid)")

if n_unique_sizes != 1:
    # Irregular groups are season-boundary dates with an incomplete diurnal
    # cycle after the UTC->LST shift; drop those dates entirely (same
    # treatment as the 9/30 drop elsewhere in the pipeline).
    size_counts = group_sizes.value_counts()
    majority_size = int(size_counts.idxmax())
    print(f"  [info] group sizes found: {dict(size_counts)} -- majority = {majority_size}")
    irregular_keys = group_sizes[group_sizes != majority_size]
    irregular_dates = sorted(set(k[0] for k in irregular_keys.index))
    print(f"  [info] {len(irregular_keys):,} irregular (date, lat, lon) groups across "
          f"{len(irregular_dates)} date(s): {irregular_dates[:10]}{' ...' if len(irregular_dates) > 10 else ''}")
    n_before_drop = len(all_layers_df)
    all_layers_df = all_layers_df[~all_layers_df["date"].isin(irregular_dates)].copy()
    print(f"  [info] dropped {n_before_drop - len(all_layers_df):,} rows; {len(all_layers_df):,} remain")
    group_sizes = all_layers_df.groupby(["date", "lat", "lon"]).size()
    assert group_sizes.nunique() == 1, "Still inconsistent group sizes after dropping irregular dates -- investigate."
    print("  [check] group sizes now uniform -- proceeding with the fast reshape path.")

n_hours = int(group_sizes.iloc[0])
del group_sizes
sorted_df = all_layers_df.sort_values(["lat", "lon", "date", "time"]).reset_index(drop=True)
del all_layers_df
gc.collect()

n_groups = len(sorted_df) // n_hours
assert len(sorted_df) % n_hours == 0, f"Total rows ({len(sorted_df)}) not divisible by n_hours ({n_hours})."
keys_df = sorted_df.iloc[::n_hours][["date", "lat", "lon"]].reset_index(drop=True)
assert len(keys_df) == n_groups, "Key extraction produced an unexpected number of groups."

diurnal_q_arr = sorted_df["int_q"].values.reshape(n_groups, n_hours)
diurnal_bl_q_arr = sorted_df["bl_int_q"].values.reshape(n_groups, n_hours)
diurnal_lt_q_arr = sorted_df["lt_int_q"].values.reshape(n_groups, n_hours)

check_group_idx = min(1000, n_groups - 1)
check_key = tuple(keys_df.iloc[check_group_idx])
slow_check = sorted_df[
    (sorted_df["date"] == check_key[0]) & (sorted_df["lat"] == check_key[1]) & (sorted_df["lon"] == check_key[2])
]["int_q"].values
assert len(slow_check) == n_hours and np.allclose(
    np.sort(slow_check), np.sort(diurnal_q_arr[check_group_idx]), equal_nan=True
), "Reshape-based grouping does not match a direct filter -- investigate before proceeding."
print(f"  [check] spot-check on group {check_group_idx} confirms reshape matches direct filtering (NaN-aware).")

nan_group_mask = np.isnan(diurnal_bl_q_arr).any(axis=1)
if nan_group_mask.any():
    nan_group_idx = int(np.argmax(nan_group_mask))
    nan_key = tuple(keys_df.iloc[nan_group_idx])
    slow_nan_check = sorted_df[
        (sorted_df["date"] == nan_key[0]) & (sorted_df["lat"] == nan_key[1]) & (sorted_df["lon"] == nan_key[2])
    ]["bl_int_q"].values
    assert len(slow_nan_check) == n_hours and np.allclose(
        np.sort(slow_nan_check), np.sort(diurnal_bl_q_arr[nan_group_idx]), equal_nan=True
    ), "NaN-containing group spot-check failed -- investigate before proceeding."
    print(f"  [check] NaN-containing spot-check on group {nan_group_idx} (gridpoint {nan_key[1:]}) also matches.")
else:
    print("  [info] no NaN-containing bl_int_q group found (unexpected if terrain masking is active).")

# MEMORY: the sorted 87M-row table is no longer needed once the arrays exist.
diurnal_q_arr = diurnal_q_arr.copy()
diurnal_bl_q_arr = diurnal_bl_q_arr.copy()
diurnal_lt_q_arr = diurnal_lt_q_arr.copy()
del sorted_df
gc.collect()
print("  [memory] freed the sorted all_layers_df table.")

# NaN summary computed from the arrays directly (no re-stacking of list columns)
print("\nGroup-level NaN summary (per date x gridpoint, all 8 hours considered together):")
for name, arr in (("column (diurnal_q)", diurnal_q_arr), ("BL (diurnal_bl_q)", diurnal_bl_q_arr), ("LT (diurnal_lt_q)", diurnal_lt_q_arr)):
    n_all = int(np.all(np.isnan(arr), axis=1).sum())
    n_any = int(np.any(np.isnan(arr), axis=1).sum())
    print(f"  {name}: {n_all:,}/{len(arr):,} groups fully NaN, {n_any:,}/{len(arr):,} with ANY NaN hour "
          f"({100 * n_any / len(arr):.4f}%)")

diurnal_q_df = keys_df.copy()
del keys_df
diurnal_q_df["diurnal_q"] = list(diurnal_q_arr)
diurnal_q_df["diurnal_bl_q"] = list(diurnal_bl_q_arr)
diurnal_q_df["diurnal_lt_q"] = list(diurnal_lt_q_arr)
del diurnal_q_arr, diurnal_bl_q_arr, diurnal_lt_q_arr
gc.collect()

diurnal_q_df["diurnal_dqdt"] = diurnal_q_df["diurnal_q"].apply(diurnal_derivative)
diurnal_q_df["diurnal_bl_dqdt"] = diurnal_q_df["diurnal_bl_q"].apply(diurnal_derivative)
diurnal_q_df["diurnal_lt_dqdt"] = diurnal_q_df["diurnal_lt_q"].apply(diurnal_derivative)

diurnal_q_df = diurnal_q_df.rename(columns={"lat": "latitude", "lon": "longitude"})
diurnal_q_df["date"] = pd.to_datetime(diurnal_q_df["date"])

diurnal_q_df.to_pickle(OUT_PATH)
print(f"\nSaved: {OUT_PATH}")