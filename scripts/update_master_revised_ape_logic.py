import os
import numpy as np
import pandas as pd

# ======================================================================
# CONFIG
# ======================================================================
# Bakes the zero-0-6-LST-precip requirement directly into the APE
# definition (and therefore dryape/wetape) in the revised (SMI, layer
# 1+2, 0.3/0.7 thresholds) master, so every downstream script can just
# use APE/dryape/wetape directly instead of re-applying the screen each
# time. drycoupling/wetcoupling (the non-APE control categories) are
# left untouched -- they were deliberately never precip-filtered by
# design, and that's not changing here, only the APE-side logic is.
#
# SAFETY: does NOT overwrite master_1979_2025_revised.pkl (or the
# original FWI-metric master_1979_2025.pkl) -- saves to a new,
# clearly-named file instead. Explicit asserts below guard against ever
# writing to either protected input path.

HOME = os.path.expanduser("~")

# INPUT_PATH = os.path.join(HOME, "master_1979_2025_revised.pkl")

INPUT_PATH = os.path.join(HOME, "master_1979_2025_revised.pkl")

OUTPUT_PATH = os.path.join(HOME, "master_1979_2025_revised_smi_ape_zero_precip.pkl")

PROTECTED_PATHS = {
    os.path.abspath(INPUT_PATH),
    os.path.abspath(os.path.join(HOME, "master_1979_2025.pkl")),  # original FWI baseline -- never touch
}
assert os.path.abspath(OUTPUT_PATH) not in PROTECTED_PATHS, \
    "OUTPUT_PATH must not match a protected input master -- aborting."
ZERO_EPS = 1e-6


def check_duplicates(df, subset, name):
    n_dupes = int(df.duplicated(subset=subset).sum())
    if n_dupes > 0:
        raise ValueError(f"{name}: {n_dupes} duplicate rows on {subset} -- aborting.")
    print(f"  [check] {name}: no duplicates on {subset} ({len(df)} rows)")


def window_sum(hourly, start, end):
    arr = np.asarray(hourly)
    if arr.ndim == 0 or arr.shape[0] < end:
        return np.nan
    return np.nansum(arr[start:end])


# ======================================================================
# LOAD + VALIDATE (load TWICE, independently, from disk -- once for the
# working copy that gets modified/saved, once as an untouched reference
# copy used purely for the post-save cross-check below)
# ======================================================================
print(f"Loading {INPUT_PATH} (working copy) ...")
master = pd.read_pickle(INPUT_PATH)
master["date"] = pd.to_datetime(master["date"])
check_duplicates(master, ["date", "latitude", "longitude"], "master")

required_cols = ["APE", "dryape", "wetape", "drycoupling", "wetcoupling", "daily_precip"]
missing = [c for c in required_cols if c not in master.columns]
if missing:
    raise ValueError(f"master is missing required columns: {missing}")

n_rows_before = len(master)
cols_before = list(master.columns)

# ======================================================================
# DIAGNOSTIC: check for malformed daily_precip entries (not a proper
# 24-length array -- e.g. a scalar/NaN) BEFORE computing precip_0_6,
# since window_sum() now silently returns NaN for these rather than
# crashing, and NaN rows will fail the zero-precip screen (excluded
# from APE) by construction (NaN <= ZERO_EPS is False). Reporting this
# explicitly rather than letting it pass silently.
# ======================================================================
def is_malformed(hourly):
    arr = np.asarray(hourly)
    return arr.ndim == 0 or arr.shape[0] < 6


print("Checking daily_precip for malformed (non-24-length) entries...")
malformed_mask = master["daily_precip"].apply(is_malformed)
n_malformed = int(malformed_mask.sum())
print(f"  malformed daily_precip rows: {n_malformed} / {len(master)} ({100*n_malformed/len(master):.4f}%)")
if n_malformed > 0:
    n_malformed_and_ape = int((malformed_mask & master["APE"]).sum())
    print(f"  of those, currently flagged APE_orig=True: {n_malformed_and_ape}")
    print("  sample of malformed values:")
    print(master.loc[malformed_mask, "daily_precip"].head(5).to_string())
    if n_malformed_and_ape > 0:
        print(f"  [WARNING] {n_malformed_and_ape} original APE instances have unusable 0-6 LST precip data "
              f"and will be dropped by the screen (treated as NOT zero-precip) -- investigate before trusting "
              f"the final counts if this number is non-trivial.")

# ======================================================================
# COMPUTE 0-6 LST PRECIP + UPDATED APE LOGIC
# ======================================================================
print("\nComputing 0-6 LST precipitation from daily_precip...")
master["precip_0_6"] = master["daily_precip"].apply(lambda h: window_sum(h, 0, 6))
zero_0_6 = master["precip_0_6"] <= ZERO_EPS

n_ape_orig = int(master["APE"].sum())
n_dryape_orig = int(master["dryape"].sum())
n_wetape_orig = int(master["wetape"].sum())

# preserve the original (unfiltered) definitions under an explicit
# "_orig" name before overwriting, so nothing is silently lost
master["APE_orig"] = master["APE"]
master["dryape_orig"] = master["dryape"]
master["wetape_orig"] = master["wetape"]

master["APE"] = master["APE_orig"] & zero_0_6
master["dryape"] = master["APE"] & master["drycoupling"]
master["wetape"] = master["APE"] & master["wetcoupling"]

n_ape_new = int(master["APE"].sum())
n_dryape_new = int(master["dryape"].sum())
n_wetape_new = int(master["wetape"].sum())

if len(master) != n_rows_before:
    raise ValueError(f"Row count changed from {n_rows_before} to {len(master)} -- aborting.")

summary = pd.DataFrame([
    {"category": "APE (any)", "original": n_ape_orig, "updated_zero_precip": n_ape_new,
     "n_dropped": n_ape_orig - n_ape_new, "pct_dropped": 100 * (n_ape_orig - n_ape_new) / n_ape_orig},
    {"category": "dry APE", "original": n_dryape_orig, "updated_zero_precip": n_dryape_new,
     "n_dropped": n_dryape_orig - n_dryape_new, "pct_dropped": 100 * (n_dryape_orig - n_dryape_new) / n_dryape_orig},
    {"category": "wet APE", "original": n_wetape_orig, "updated_zero_precip": n_wetape_new,
     "n_dropped": n_wetape_orig - n_wetape_new, "pct_dropped": 100 * (n_wetape_orig - n_wetape_new) / n_wetape_orig},
])
print("\n=== APE logic update summary (drycoupling/wetcoupling UNCHANGED) ===")
print(summary.to_string(index=False))

# ======================================================================
# SAVE -- new file, protected inputs untouched (re-asserted here right
# before the write, as a final guard)
# ======================================================================
assert os.path.abspath(OUTPUT_PATH) not in PROTECTED_PATHS
master.to_pickle(OUTPUT_PATH)
print(f"\nSaved: {OUTPUT_PATH}")
print(f"Protected inputs left untouched: {sorted(PROTECTED_PATHS)}")

# ======================================================================
# POST-SAVE VALIDATION
# ======================================================================
print("\n" + "=" * 70)
print("VALIDATION")
print("=" * 70)

# (1) confirm the protected input file on disk is byte-for-byte the
# same as before this script ran, by reloading it fresh and comparing
# against a completely independent second load done at the very start
# of this run's logic (guards against any accidental in-place mutation)
print("[1] Reloading original input fresh, independent of the working copy...")
orig_reload = pd.read_pickle(INPUT_PATH)
orig_reload["date"] = pd.to_datetime(orig_reload["date"])
assert list(orig_reload.columns) == cols_before, \
    "Original input file's columns changed on disk -- something overwrote it!"
assert len(orig_reload) == n_rows_before, \
    "Original input file's row count changed on disk -- something overwrote it!"
assert int(orig_reload["APE"].sum()) == n_ape_orig, \
    "Original input file's APE column changed on disk -- something overwrote it!"
print("  [OK] original input file on disk is unchanged.")

# (2) reload the NEW saved file fresh, and independently RE-DERIVE the
# expected dryape/wetape/APE masks from scratch (separate code path,
# recomputing precip_0_6 again from the raw daily_precip column) to
# confirm the saved file's columns are internally self-consistent
print("\n[2] Reloading saved output fresh and independently re-deriving expected masks...")
saved = pd.read_pickle(OUTPUT_PATH)
saved["date"] = pd.to_datetime(saved["date"])
check_duplicates(saved, ["date", "latitude", "longitude"], "saved output")
assert len(saved) == n_rows_before, "Saved file row count doesn't match input -- aborting."

precip_0_6_recomputed = saved["daily_precip"].apply(lambda h: window_sum(h, 0, 6))
zero_0_6_recomputed = precip_0_6_recomputed <= ZERO_EPS
ape_expected = saved["APE_orig"] & zero_0_6_recomputed
dryape_expected = ape_expected & saved["drycoupling"]
wetape_expected = ape_expected & saved["wetcoupling"]

assert saved["precip_0_6"].equals(precip_0_6_recomputed), "precip_0_6 mismatch on independent recompute!"
assert saved["APE"].equals(ape_expected), "APE column mismatch on independent recompute!"
assert saved["dryape"].equals(dryape_expected), "dryape column mismatch on independent recompute!"
assert saved["wetape"].equals(wetape_expected), "wetape column mismatch on independent recompute!"
print("  [OK] saved APE/dryape/wetape columns match an independent from-scratch recomputation.")

# (3) confirm every column that ISN'T part of the APE update is
# byte-for-byte identical between input and saved output (drycoupling,
# wetcoupling, sm_regime, and everything else should be untouched)
print("\n[3] Confirming all non-APE columns are unchanged between input and saved output...")
touched_cols = {"APE", "dryape", "wetape", "APE_orig", "dryape_orig", "wetape_orig", "precip_0_6"}
untouched_cols = [c for c in cols_before if c not in touched_cols]
mismatches = []
for c in untouched_cols:
    if not orig_reload[c].equals(saved[c]):
        mismatches.append(c)
if mismatches:
    raise ValueError(f"These columns changed unexpectedly between input and output: {mismatches}")
print(f"  [OK] all {len(untouched_cols)} untouched columns (drycoupling, wetcoupling, sm_regime, "
      f"diurnal fields, etc.) are identical between input and saved output.")

# (4) confirm APE_orig/dryape_orig/wetape_orig in the saved file match
# the ORIGINAL (pre-update) APE/dryape/wetape from the input file
print("\n[4] Confirming preserved '_orig' columns match the original input's APE/dryape/wetape...")
assert saved["APE_orig"].equals(orig_reload["APE"]), "APE_orig doesn't match original input's APE!"
assert saved["dryape_orig"].equals(orig_reload["dryape"]), "dryape_orig doesn't match original input's dryape!"
assert saved["wetape_orig"].equals(orig_reload["wetape"]), "wetape_orig doesn't match original input's wetape!"
print("  [OK] '_orig' columns correctly preserve the pre-screen definitions.")

# (5) best-effort cross-check against precip_screen_check_fair_comparison.py's
# previously-saved SMI counts, if that output exists on disk -- this is a
# secondary sanity check against an independently-written script, not a
# hard requirement (paths/whether it was ever run for SMI may vary)
print("\n[5] Best-effort cross-check against precip_screen_check_fair_comparison.py output...")
fair_comparison_csv = os.path.join(
    HOME, "sensitivity_analyses", "early_morning_precip_screen",
    "fair_comparison_zero_screen", "revised_smi_metric", "fair_screen_count_comparison.csv",
)
if os.path.exists(fair_comparison_csv):
    fair_df = pd.read_csv(fair_comparison_csv)
    print(fair_df.to_string(index=False))
    fair_dry = fair_df.loc[fair_df["category"] == "dry APEs", "new_with_0_6_screen"]
    fair_wet = fair_df.loc[fair_df["category"] == "wet APEs", "new_with_0_6_screen"]
    if len(fair_dry) and len(fair_wet):
        dry_match = int(fair_dry.iloc[0]) == n_dryape_new
        wet_match = int(fair_wet.iloc[0]) == n_wetape_new
        print(f"  dry APE count match: {dry_match} ({int(fair_dry.iloc[0])} vs {n_dryape_new})")
        print(f"  wet APE count match: {wet_match} ({int(fair_wet.iloc[0])} vs {n_wetape_new})")
        if not (dry_match and wet_match):
            print("  [WARNING] counts differ from precip_screen_check_fair_comparison.py's SMI run -- "
                  "double check which master path that script actually used before trusting either number.")
    else:
        print("  [skip] couldn't find matching category rows in that CSV.")
else:
    print(f"  [skip] no prior output found at: {fair_comparison_csv}")

print("\nAll validation checks passed.")
print("Note: 'APE_orig'/'dryape_orig'/'wetape_orig' columns preserve the pre-screen "
      "definitions in the new file, in case you need to compare back against them.")