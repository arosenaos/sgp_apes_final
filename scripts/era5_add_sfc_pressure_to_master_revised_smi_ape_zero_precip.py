import os
import glob
import pickle
import time
import pandas as pd
import xarray as xr

t_script_start = time.time()

# ======================================================================
# Adds surface pressure ("average_sp") onto the FINAL revised master
# (SMI metric, layers 1+2, 0.3/0.7 thresholds; symmetric zero 0-6 LST
# precip screen), so the advection/convergence profile scripts can use
# it for the below-surface level mask.
#
# This is a script version of era5_create_master_with_sfc_pressure_for_moisture_budget.ipynb,
# re-pointed at the current final master and given a new output filename.
# Never overwrites any existing master or pickle -- writes to a brand
# new path.
# ======================================================================

HOME = os.path.expanduser("~")
# IN_MASTER_PATH = os.path.join(HOME, "master_1979_2025_revised_smi_ape_zero_precip.pkl")
# OUT_MASTER_PATH = os.path.join(HOME, "master_w_sp_1979_2025_revised_smi_ape_zero_precip.pkl")

IN_MASTER_PATH = os.path.join(
    HOME, "master_1979_2025_revised_smi_tertiles_ape_zero_precip.pkl"
)

OUT_MASTER_PATH = os.path.join(
    HOME, "master_w_sp_1979_2025_revised_smi_tertiles_ape_zero_precip.pkl"
)

if os.path.exists(OUT_MASTER_PATH):
    raise FileExistsError(
        f"{OUT_MASTER_PATH} already exists -- refusing to overwrite. "
        f"Delete/rename it first if you intend to regenerate it."
    )

SFC_FILE_PATH = os.path.join(HOME, "data", "era5sgp", "era5_sl_surface_terms_full_sgp")
LAT_SLICE = slice(39, 30)
LON_SLICE = slice(-105, -95)
WARM_MONTHS = [5, 6, 7, 8, 9]
YEAR_MIN, YEAR_MAX = 1979, 2025

# ----------------------------------------------------------------------
# Load surface pressure (unchanged from the notebook)
# ----------------------------------------------------------------------
print("Loading surface pressure files...")
files = sorted(glob.glob(os.path.join(SFC_FILE_PATH, "*.nc")))
if not files:
    raise FileNotFoundError(f"No .nc files found under {SFC_FILE_PATH}")

ds0 = xr.open_dataset(files[0])
keep = {"sp"}
drop = [v for v in ds0.data_vars if v not in keep]
ds0.close()

# NOTE: parallel=True previously caused a segfault here -- the netCDF/HDF5
# libraries on this system are apparently not thread-safe for concurrent
# file opens, so back to parallel=False (serial file opening). Keeping
# data_vars/coords="minimal" + compat="override", which skip xarray's
# default full cross-file consistency checking of every non-concatenated
# variable/coordinate -- this part doesn't involve concurrent file access
# and is safe; it just changes how the already-opened files get combined.
sfc_sp = xr.open_mfdataset(
    files, combine="by_coords", parallel=False, drop_variables=drop, chunks={"time": 24},
    data_vars="minimal", coords="minimal", compat="override",
)
sfc_sp = sfc_sp.sel(latitude=LAT_SLICE, longitude=LON_SLICE)
sfc_sp = sfc_sp.assign_coords(valid_time=sfc_sp["valid_time"] - pd.Timedelta(hours=6))
sp = sfc_sp["sp"]

sp = sp.sel(
    valid_time=(
        (sp.valid_time.dt.year >= YEAR_MIN)
        & (sp.valid_time.dt.year <= YEAR_MAX)
        & (sp.valid_time.dt.month.isin(WARM_MONTHS))
    )
)

sp_daily = sp.resample(valid_time="1D").mean().dropna(dim="valid_time", how="all")
sp_daily = sp_daily.rename({"valid_time": "date"})
sp_daily_df = sp_daily.to_dataset(name="sp_daily").to_dataframe().reset_index()
print(f"  sp_daily_df: {len(sp_daily_df):,} rows")

# ----------------------------------------------------------------------
# Load the FINAL revised master (SMI + zero-precip screen) -- this is
# the one change from the notebook: was master_1979_2025_revised.pkl,
# now the current final master.
# ----------------------------------------------------------------------
print(f"Loading master: {IN_MASTER_PATH}")
with open(IN_MASTER_PATH, "rb") as f:
    master = pickle.load(f)
master["date"] = pd.to_datetime(master["date"])
n_before_merge = len(master)
print(f"  master: {n_before_merge:,} rows")

required_cols = ["dryape", "wetape", "date", "latitude", "longitude"]
missing = [c for c in required_cols if c not in master.columns]
if missing:
    raise ValueError(f"master is missing required column(s) {missing} -- aborting.")

# [check] sanity print -- compare against the known final counts from the
# funnel table (dry coupling APEs=475,284 / wet coupling APEs=113,948) so
# a mismatch here would immediately signal we loaded the wrong master.
# print(f"  [check] dryape count: {master['dryape'].sum():,} (expected 475,284)")
# print(f"  [check] wetape count: {master['wetape'].sum():,} (expected 113,948)")
# if master["dryape"].sum() != 475284 or master["wetape"].sum() != 113948:
#     print("  [WARNING] dryape/wetape counts do not match the expected funnel-table values -- "
#           "double check this is the right master before trusting the merge below.")

print(f"  [check] dryape count: {master['dryape'].sum():,} (expected 302,294)")
print(f"  [check] wetape count: {master['wetape'].sum():,} (expected 212,659)")

if master["dryape"].sum() != 302294 or master["wetape"].sum() != 212659:
    print("  [WARNING] dryape/wetape counts do not match the expected funnel-table values -- "
          "double check this is the right master before trusting the merge below.")

# ----------------------------------------------------------------------
# Merge surface pressure onto master (unchanged logic from the notebook)
# ----------------------------------------------------------------------
master_w_sp = master.merge(
    sp_daily_df[["date", "latitude", "longitude", "sp_daily"]],
    on=["date", "latitude", "longitude"],
    how="left",
)
if len(master_w_sp) != n_before_merge:
    raise ValueError(
        f"Merge changed row count from {n_before_merge:,} to {len(master_w_sp):,} -- aborting."
    )
print(f"  [check] merge preserved row count: {len(master_w_sp):,}")

master_w_sp = master_w_sp.rename(columns={"sp_daily": "average_sp"})

n_missing_sp = int(master_w_sp["average_sp"].isna().sum())
print(f"  [check] average_sp missing for {n_missing_sp:,} of {len(master_w_sp):,} rows "
      f"({100 * n_missing_sp / len(master_w_sp):.3f}%)")

# ----------------------------------------------------------------------
# Save under a NEW filename -- never overwrite existing pickles.
# ----------------------------------------------------------------------
with open(OUT_MASTER_PATH, "wb") as f:
    pickle.dump(master_w_sp, f)
print(f"\nSaved: {OUT_MASTER_PATH}")

t_script_end = time.time()
print(f"Total runtime: {(t_script_end - t_script_start)/60:.1f} min")