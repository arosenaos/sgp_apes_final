import os
import glob
import numpy as np
import pandas as pd

# ======================================================================
# Rebuilds diurnal_q_df from the TERRAIN-MASKED all_layers_df (produced
# by era5_time_tendency_script_fast_terrain_masked.py), mirroring the
# exact reshape + dq/dt-derivative logic already in
# sm_sensitivity_pipeline.py's Step 1b -- just repointed at the new
# terrain-masked source, saved to a NEW cache path so the existing
# (unmasked) diurnal_q_df.pkl is never touched.
#
# This is a standalone script rather than part of the big 11-variant
# sensitivity loop because it doesn't depend on any soil-moisture
# variant at all -- same "static, computed once" tier as the original.
#
# NaN handling: at gridpoints where a layer's window is fully below
# ground (per average_sp), that layer's int_q for that gridpoint is NaN
# at every hour of every day. The reshape trick doesn't care -- NaN is
# just a normal float value that rides along in the array, and
# np.gradient (diurnal_derivative) correctly propagates NaN into the
# corresponding dq/dt slot rather than silently zero-filling. The one
# place this needs explicit handling is the reshape spot-check, which
# must compare with NaN-aware equality (plain np.allclose treats NaN !=
# NaN and would spuriously fail on a NaN-containing spot-check group).
# ======================================================================

HOME = os.path.expanduser("~")
CACHE_DIR = os.path.join(HOME, "sensitivity_analysis_cache")
os.makedirs(CACHE_DIR, exist_ok=True)

ALL_LAYERS_DF_PATH = os.path.join(HOME, "all_layers_df_1979_2025_FAST_terrain_masked.pkl")
ALL_LAYERS_DF_PARTS_DIR = os.path.join(HOME, "all_layers_df_1979_2025_FAST_terrain_masked_parts")
OUT_PATH = os.path.join(CACHE_DIR, "diurnal_q_df_terrain_masked.pkl")


def diurnal_derivative(q_list):
    q_array = np.array(q_list, dtype=float)
    dt_hours = 3
    dq_dt = np.gradient(q_array, dt_hours)  # mm/hour (NaN in -> NaN out, propagates correctly)
    return list(dq_dt * 24)  # mm/day


# ----------------------------------------------------------------------
# Load the terrain-masked all_layers_df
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
        "run era5_time_tendency_script_fast_terrain_masked.py first."
    )
print(f"all_layers_df shape: {all_layers_df.shape}")
n_nan_int_q = int(all_layers_df["int_q"].isna().sum())
n_nan_bl = int(all_layers_df["bl_int_q"].isna().sum())
n_nan_lt = int(all_layers_df["lt_int_q"].isna().sum())
print(f"  [info] NaN counts (expected from terrain masking): int_q={n_nan_int_q:,}, "
      f"bl_int_q={n_nan_bl:,}, lt_int_q={n_nan_lt:,} (of {len(all_layers_df):,} rows)")

# ----------------------------------------------------------------------
# Reshape into diurnal arrays (same fast path as sm_sensitivity_pipeline.py,
# with a NaN-aware spot-check)
# ----------------------------------------------------------------------
group_sizes = all_layers_df.groupby(["date", "lat", "lon"]).size()
n_unique_sizes = group_sizes.nunique()
print(f"  [check] distinct group sizes found: {n_unique_sizes} (expect 1 for the fast path to be valid)")

if n_unique_sizes != 1:
    # Falling back to groupby(...).agg(list) over ~11 million groups is a
    # known-slow pandas pattern (see comment above) -- and worse, it would
    # produce MIXED-LENGTH arrays (e.g. some rows with 8 hours, some with
    # 6), which breaks np.stack() downstream in the figure1/dq-dt scripts
    # outright. These irregular groups are almost certainly season-boundary
    # dates (first/last day of MJJAS with an incomplete diurnal cycle after
    # the UTC->LST shift) -- the SAME kind of artifact this pipeline already
    # drops entirely elsewhere (9/30 is dropped for being an incomplete day
    # in multiple other scripts). So: identify the irregular dates and drop
    # them outright, rather than trying to carry partial-length arrays.
    size_counts = group_sizes.value_counts()
    majority_size = int(size_counts.idxmax())
    print(f"  [info] group sizes found: {dict(size_counts)} -- majority = {majority_size}")

    irregular_keys = group_sizes[group_sizes != majority_size]
    irregular_dates = sorted(set(k[0] for k in irregular_keys.index))
    print(f"  [info] {len(irregular_keys):,} irregular (date, lat, lon) groups found, spanning "
          f"{len(irregular_dates)} distinct date(s): "
          f"{irregular_dates[:10]}{' ...' if len(irregular_dates) > 10 else ''}")
    print("  Dropping these date(s) entirely (incomplete diurnal cycle, same treatment as the "
          "existing 9/30 drop elsewhere in this pipeline) rather than using the slow list-agg "
          "fallback, which would also produce mixed-length arrays.")

    n_before_drop = len(all_layers_df)
    all_layers_df = all_layers_df[~all_layers_df["date"].isin(irregular_dates)].copy()
    print(f"  [info] dropped {n_before_drop - len(all_layers_df):,} rows across "
          f"{len(irregular_dates)} irregular date(s); {len(all_layers_df):,} rows remain")

    group_sizes = all_layers_df.groupby(["date", "lat", "lon"]).size()
    assert group_sizes.nunique() == 1, (
        "Still inconsistent group sizes after dropping irregular dates -- investigate further "
        "before proceeding (the boundary-date hypothesis may be wrong)."
    )
    print("  [check] group sizes now uniform after dropping irregular dates -- proceeding with "
          "the fast reshape path.")

n_hours = int(group_sizes.iloc[0])
sorted_df = all_layers_df.sort_values(["lat", "lon", "date", "time"]).reset_index(drop=True)
n_groups = len(sorted_df) // n_hours
assert len(sorted_df) % n_hours == 0, (
    f"Total rows ({len(sorted_df)}) not evenly divisible by n_hours ({n_hours}) -- unexpected."
)
keys_df = sorted_df.iloc[::n_hours][["date", "lat", "lon"]].reset_index(drop=True)
assert len(keys_df) == n_groups, "Key extraction produced an unexpected number of groups."

diurnal_q_arr = sorted_df["int_q"].values.reshape(n_groups, n_hours)
diurnal_bl_q_arr = sorted_df["bl_int_q"].values.reshape(n_groups, n_hours)
diurnal_lt_q_arr = sorted_df["lt_int_q"].values.reshape(n_groups, n_hours)

# Spot-check: reconstruct one group the slow (unambiguous) way and confirm
# it matches the fast reshape result. equal_nan=True since terrain-masked
# groups can legitimately be all-NaN, and plain allclose would treat
# NaN != NaN as a mismatch.
check_group_idx = min(1000, n_groups - 1)
check_key = tuple(keys_df.iloc[check_group_idx])
slow_check = sorted_df[
    (sorted_df["date"] == check_key[0]) & (sorted_df["lat"] == check_key[1]) & (sorted_df["lon"] == check_key[2])
]["int_q"].values
fast_check = diurnal_q_arr[check_group_idx]
assert len(slow_check) == len(fast_check) and np.allclose(
    np.sort(slow_check), np.sort(fast_check), equal_nan=True
), (
    "Reshape-based grouping does not match a direct filter for a sample group -- "
    "do not trust the fast path; investigate before proceeding."
)
print(f"  [check] spot-check on group {check_group_idx} confirms reshape matches direct filtering "
      f"(NaN-aware).")

# Second spot-check deliberately targeting a likely terrain-affected group,
# if one exists in this sample -- confirms NaN propagation specifically,
# not just the common all-valid case.
nan_group_mask = np.isnan(diurnal_bl_q_arr).any(axis=1)
if nan_group_mask.any():
    nan_group_idx = int(np.argmax(nan_group_mask))
    nan_key = tuple(keys_df.iloc[nan_group_idx])
    slow_nan_check = sorted_df[
        (sorted_df["date"] == nan_key[0]) & (sorted_df["lat"] == nan_key[1]) & (sorted_df["lon"] == nan_key[2])
    ]["bl_int_q"].values
    fast_nan_check = diurnal_bl_q_arr[nan_group_idx]
    assert len(slow_nan_check) == len(fast_nan_check) and np.allclose(
        np.sort(slow_nan_check), np.sort(fast_nan_check), equal_nan=True
    ), "NaN-containing group spot-check failed -- investigate before proceeding."
    print(f"  [check] NaN-containing spot-check on group {nan_group_idx} (gridpoint {nan_key[1:]}) "
          f"also matches direct filtering.")
else:
    print("  [info] no NaN-containing bl_int_q group found in this dataset to spot-check "
          "(unexpected if terrain masking is active -- double check upstream output).")

diurnal_q_df = keys_df.copy()
diurnal_q_df["diurnal_q"] = list(diurnal_q_arr)
diurnal_q_df["diurnal_bl_q"] = list(diurnal_bl_q_arr)
diurnal_q_df["diurnal_lt_q"] = list(diurnal_lt_q_arr)

diurnal_q_df["diurnal_dqdt"] = diurnal_q_df["diurnal_q"].apply(diurnal_derivative)
diurnal_q_df["diurnal_bl_dqdt"] = diurnal_q_df["diurnal_bl_q"].apply(diurnal_derivative)
diurnal_q_df["diurnal_lt_dqdt"] = diurnal_q_df["diurnal_lt_q"].apply(diurnal_derivative)

diurnal_q_df_renamed = diurnal_q_df.rename(columns={"lat": "latitude", "lon": "longitude"})
diurnal_q_df_renamed["date"] = pd.to_datetime(diurnal_q_df_renamed["date"])

# ----------------------------------------------------------------------
# Summary of how many (date, gridpoint) groups ended up fully/partially
# NaN for each layer -- quick read on how much of the record is affected
# before this feeds Figure 1 / dq/dt downstream.
# ----------------------------------------------------------------------
def summarize_nan_groups(df, col, name):
    arrs = np.stack(df[col].values)
    n_all_nan = int(np.all(np.isnan(arrs), axis=1).sum())
    n_any_nan = int(np.any(np.isnan(arrs), axis=1).sum())
    n_total = len(df)
    print(f"  {name}: {n_all_nan:,}/{n_total:,} groups fully NaN (all 8 hours), "
          f"{n_any_nan:,}/{n_total:,} groups with ANY NaN hour "
          f"({100*n_any_nan/n_total:.4f}%)")

print("\nGroup-level NaN summary (per date x gridpoint, all 8 hours considered together):")
summarize_nan_groups(diurnal_q_df_renamed, "diurnal_q", "column (diurnal_q)")
summarize_nan_groups(diurnal_q_df_renamed, "diurnal_bl_q", "BL (diurnal_bl_q)")
summarize_nan_groups(diurnal_q_df_renamed, "diurnal_lt_q", "LT (diurnal_lt_q)")

diurnal_q_df_renamed.to_pickle(OUT_PATH)
print(f"\nSaved: {OUT_PATH}")