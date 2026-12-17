import numpy as np
import os
import xarray as xr
import glob
import pandas as pd
import pickle
import gc

# ======================================================================
# SECOND REVISION -- LT LAYER CORRECTION (lt800).
#
# Identical to era5_time_tendency_script_fast_terrain_masked.py EXCEPT the
# LT window, which previously excluded 800 hPa:
#     old:  lt_pressure_mask = (60000 <= pressure) & (pressure <  80000)
#     new:  lt_pressure_mask = (60000 <= pressure) & (pressure <= 80000)
# With the old mask the LT integral ran from 775 to 600 hPa, so the
# 800-775 hPa interval was in neither layer (the BL window includes 800 hPa
# as its top). Including 800 hPa makes the LT the full 800-600 hPa layer,
# the BL (925-800 hPa) and LT adjoin with no gap and no overlap (they share
# only the 800 hPa boundary level), and the LT storage term is consistent
# with the vertical fluxes evaluated at 800 and 600 hPa. The BL and column
# windows are unchanged.
#
# Writes to NEW paths (suffix _lt800); never touches the existing
# all_layers_df files. Refuses to overwrite.
#
# --- original header (terrain-aware integration) ---
# Integrates q over each layer's fixed pressure window, using only the
# levels above each gridpoint's average surface pressure (average_sp).
# Below-ground levels are always the highest-pressure end of a window, so
# the valid remainder is contiguous and trapezoidal integration over it is
# well-defined. Also computes the original global-mask (unmasked) integral
# and cross-checks the two at gridpoints where every level in the window is
# above ground (they must match exactly there).
# ======================================================================

HOME = os.path.expanduser("~")

OUT_PATH = os.path.join(HOME, "all_layers_df_1979_2025_FAST_terrain_masked_lt800.pkl")
OUT_PARTS_DIR = os.path.join(HOME, "all_layers_df_1979_2025_FAST_terrain_masked_lt800_parts")
if os.path.exists(OUT_PATH) or (os.path.isdir(OUT_PARTS_DIR) and os.listdir(OUT_PARTS_DIR)):
    raise FileExistsError(f"{OUT_PATH} or {OUT_PARTS_DIR} already exists -- rename or delete first.")

with open(os.path.join(HOME, "pressure.pkl"), "rb") as f:
    pressure = pickle.load(f)
with open(os.path.join(HOME, "sgp_latitudes.pkl"), "rb") as f:
    latitude = pickle.load(f)
with open(os.path.join(HOME, "sgp_longitudes.pkl"), "rb") as f:
    longitude = pickle.load(f)

LAT_N, LAT_S = 39, 30
LON_W, LON_E = -105, -95
WARM_MONTHS = [5, 6, 7, 8, 9]
base_path = '/data/rong4/Data/ERA5/3hourly/quvw_US'
years = [str(year) for year in range(1979, 2023)]


def get_files(folder, component):
    files = glob.glob(os.path.join(base_path, folder, f"era5.{component}.*.nc"))
    filtered_files = [f for f in files if any(year in f for year in years)]
    return filtered_files


def list_nc_files(path, contains=None):
    path = os.path.expanduser(path)
    files = sorted(glob.glob(os.path.join(path, "*.nc")))
    if contains is not None:
        files = [f for f in files if contains in os.path.basename(f)]
    return files


q_files = get_files('specific_humidity', 'specific_humidity')
q_yz = xr.open_mfdataset(q_files, combine='by_coords', chunks={'time': 24})
q_yz = q_yz.sel(latitude=slice(LAT_N, LAT_S), longitude=slice(LON_W, LON_E))
q_yz["time"] = q_yz["time"] - pd.Timedelta(hours=6)
q_yz = q_yz.where(
    (q_yz.time.dt.month.isin(WARM_MONTHS)) & (q_yz.time.dt.year.isin(range(1979, 2023))),
    drop=True)

q_2022_2025_path = "~/data/era5sgp/era5_ml_q_full_sgp_2022_2025"
q_files_new = list_nc_files(q_2022_2025_path)
q_new = xr.open_mfdataset(q_files_new, combine="by_coords", chunks={"time": 24})
q_new = q_new.sel(latitude=slice(LAT_N, LAT_S), longitude=slice(LON_W, LON_E))
q_new = q_new.rename({"valid_time": "time", "pressure_level": "level"})
q_new["time"] = q_new["time"] - pd.Timedelta(hours=6)
q_new = q_new.where(
    (q_new.time.dt.month.isin(WARM_MONTHS)) & (q_new.time.dt.year.isin(range(2001, 2026))),
    drop=True)
q_new = q_new.sortby("level", ascending=True)

common_vars = sorted(set(q_yz.data_vars) & set(q_new.data_vars))
q_yz = q_yz[common_vars].drop_vars("expver", errors="ignore")
q_new = q_new[common_vars].drop_vars("expver", errors="ignore")
humidity = xr.concat([q_yz, q_new], dim="time", join="exact").sortby("time")
t_index = pd.Index(humidity.time.values)
dupes = t_index.duplicated(keep="first")
if dupes.any():
    humidity = humidity.isel(time=~xr.DataArray(dupes, dims="time"))

pressure = humidity['level'].data * 100

print("Loading q into memory...")
q_all = humidity['q'].load().data  # shape: (time, level, lat, lon)
print("Loaded.")

# ------------------------------------------------------------------
# Layer windows. ONLY CHANGE vs. production: LT now includes 800 hPa.
# ------------------------------------------------------------------
column_pressure_mask = pressure <= 92500
bl_pressure_mask = (80000 <= pressure) & (pressure <= 92500)
lt_pressure_mask = (60000 <= pressure) & (pressure <= 80000)
print(f"BL levels (hPa): {sorted((pressure[bl_pressure_mask] / 100).astype(int).tolist())}")
print(f"LT levels (hPa): {sorted((pressure[lt_pressure_mask] / 100).astype(int).tolist())}")

SP_MASTER_PATH = os.path.join(HOME, "master_w_sp_1979_2025_revised_smi_ape_zero_precip.pkl")
print(f"Loading average_sp from {SP_MASTER_PATH}...")
with open(SP_MASTER_PATH, "rb") as f:
    master_sp = pickle.load(f)
if "average_sp" not in master_sp.columns:
    raise ValueError(f"average_sp column not found in {SP_MASTER_PATH} -- aborting.")

gridpoint_sp = master_sp.groupby(["latitude", "longitude"])["average_sp"].mean()
del master_sp
gc.collect()

lat_vals = humidity['latitude'].data
lon_vals = humidity['longitude'].data
avg_sp_grid = np.full((len(lat_vals), len(lon_vals)), np.nan)
for i, lat in enumerate(lat_vals):
    for j, lon in enumerate(lon_vals):
        key = (lat, lon)
        if key in gridpoint_sp.index:
            avg_sp_grid[i, j] = gridpoint_sp.loc[key]

n_missing = int(np.isnan(avg_sp_grid).sum())
n_total_pts = avg_sp_grid.size
print(f"  [check] average_sp matched for {n_total_pts - n_missing}/{n_total_pts} gridpoints "
      f"({n_missing} missing)")
if n_missing > 0:
    raise ValueError(
        f"{n_missing} gridpoints in humidity's own lat/lon grid have no matching average_sp "
        f"in the master -- likely a lat/lon precision mismatch between pipelines. Aborting."
    )

g = 9.81
rho_water = 1000


def integrate_masked_global(q_all, pressure, mask):
    """Original approach: same fixed level subset used at every gridpoint."""
    q_masked = q_all[:, mask, :, :]
    p_masked = pressure[mask]
    return np.trapz(q_masked, x=p_masked, axis=1) / (g * rho_water) * 1000


def integrate_window_terrain_aware(q_all, pressure, window_mask, avg_sp_grid):
    """Per-gridpoint partial integration over the window's levels at or above
    the local surface (level pressure <= average_sp). Gridpoints with fewer
    than 2 valid levels are left NaN."""
    p_window = pressure[window_mask]
    q_window = q_all[:, window_mask, :, :]
    n_time, n_window, n_lat, n_lon = q_window.shape
    out = np.full((n_time, n_lat, n_lon), np.nan)
    n_fully_valid = n_partial = n_fully_invalid = 0
    for i in range(n_lat):
        for j in range(n_lon):
            valid = p_window <= avg_sp_grid[i, j]
            n_valid = int(valid.sum())
            if n_valid == n_window:
                n_fully_valid += 1
            elif n_valid == 0:
                n_fully_invalid += 1
                continue
            else:
                n_partial += 1
            if n_valid < 2:
                continue
            out[:, i, j] = np.trapz(q_window[:, valid, i, j], x=p_window[valid], axis=1) / (g * rho_water) * 1000
    print(f"    gridpoints: fully valid={n_fully_valid}, partially invalid={n_partial}, "
          f"fully invalid={n_fully_invalid} (of {n_lat * n_lon} total)")
    return out


print("Starting terrain-aware integration (looping over gridpoints, vectorized over time)...")
print("  column window:")
q_integrated_terrain = integrate_window_terrain_aware(q_all, pressure, column_pressure_mask, avg_sp_grid)
print("  BL window:")
bl_q_integrated_terrain = integrate_window_terrain_aware(q_all, pressure, bl_pressure_mask, avg_sp_grid)
print("  LT window:")
lt_q_integrated_terrain = integrate_window_terrain_aware(q_all, pressure, lt_pressure_mask, avg_sp_grid)
print("Terrain-aware integration complete.")

print("\nComputing original global-mask (unmasked) integration for cross-check...")
q_integrated_unmasked = integrate_masked_global(q_all, pressure, column_pressure_mask)
bl_q_integrated_unmasked = integrate_masked_global(q_all, pressure, bl_pressure_mask)
lt_q_integrated_unmasked = integrate_masked_global(q_all, pressure, lt_pressure_mask)

print("\n[cross-check] terrain-aware vs. unmasked at fully-valid gridpoints (should be ~0):")
for name, terrain_arr, unmasked_arr, bottom_bound in [
    ("column", q_integrated_terrain, q_integrated_unmasked, 92500),
    ("BL", bl_q_integrated_terrain, bl_q_integrated_unmasked, 92500),
    ("LT", lt_q_integrated_terrain, lt_q_integrated_unmasked, 80000),
]:
    fully_valid = avg_sp_grid >= bottom_bound
    diff = np.abs(terrain_arr[:, fully_valid] - unmasked_arr[:, fully_valid])
    max_diff = np.nanmax(diff) if diff.size > 0 else np.nan
    print(f"  {name}: {int(fully_valid.sum())}/{fully_valid.size} gridpoints fully valid, "
          f"max abs diff = {max_diff:.8f} "
          + ("[OK]" if (np.isnan(max_diff) or max_diff < 1e-6) else "[MISMATCH -- investigate]"))

print("\n[masking impact] fraction of (time, gridpoint) cells that are NaN:")
for name, terrain_arr in [("column", q_integrated_terrain), ("BL", bl_q_integrated_terrain), ("LT", lt_q_integrated_terrain)]:
    n_nan = int(np.isnan(terrain_arr).sum())
    print(f"  {name}: {n_nan:,} / {terrain_arr.size:,} ({100 * n_nan / terrain_arr.size:.4f}%)")

del q_all, q_integrated_unmasked, bl_q_integrated_unmasked, lt_q_integrated_unmasked
gc.collect()
print("\n[memory] freed q_all and the unmasked cross-check arrays.")

time_vals = humidity['time'].data
time_grid, lat_grid, lon_grid = np.meshgrid(time_vals, lat_vals, lon_vals, indexing='ij')

all_layers_df = pd.DataFrame({
    "time": time_grid.ravel(),
    "lat": lat_grid.ravel().astype(np.float32),
    "lon": lon_grid.ravel().astype(np.float32),
    "int_q": q_integrated_terrain.ravel().astype(np.float32),
    "bl_int_q": bl_q_integrated_terrain.ravel().astype(np.float32),
    "lt_int_q": lt_q_integrated_terrain.ravel().astype(np.float32),
})
del q_integrated_terrain, bl_q_integrated_terrain, lt_q_integrated_terrain, time_grid, lat_grid, lon_grid
gc.collect()
all_layers_df['date'] = pd.to_datetime(all_layers_df['time']).dt.normalize()

print(f"\nall_layers_df shape: {all_layers_df.shape}")
print(f"all_layers_df memory usage: {all_layers_df.memory_usage(deep=True).sum() / 1e9:.2f} GB")

all_layers_df.to_pickle(OUT_PATH)
print(f"Saved all_layers_df to {OUT_PATH}")

os.makedirs(OUT_PARTS_DIR, exist_ok=True)
n = len(all_layers_df)
edges = np.linspace(0, n, 4, dtype=int)
for k in range(3):
    p = os.path.join(OUT_PARTS_DIR, f"all_layers_df_1979_2025_FAST_terrain_masked_lt800_part{k + 1:02d}_of_03.pkl")
    all_layers_df.iloc[edges[k]:edges[k + 1]].to_pickle(p)
    print(f"Saved part {k + 1}/3: {p}  (rows {edges[k]}:{edges[k + 1]})")

print("Done.")