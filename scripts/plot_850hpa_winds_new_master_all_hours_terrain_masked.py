import os
import glob
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from matplotlib.patches import Rectangle
from matplotlib.gridspec import GridSpec

# ======================================================================
# 850 hPa wind composite check on the NEW master
# (master_w_sp_1979_2025_revised_smi_ape_zero_precip.pkl), using the OLD
# classification method (fixed >20 grid points, dry XOR wet).
#
# UPDATED from plot_850hpa_winds_new_master_0_6_12lst.py:
#   - ALL 8 three-hourly LST slots now (0,3,6,9,12,15,18,21), not just 0/6/12.
#   - TERRAIN-MASKED: gridpoints where average_sp puts 850 hPa (85000 Pa)
#     below the local surface are NaN'd out of the composite entirely --
#     same average_sp-based masking convention used everywhere else in
#     this project (qw, dq/dt, BL/LT integration). average_sp is treated
#     as a per-GRIDPOINT static quantity (averaged over all dates at that
#     lat/lon), matching that same established convention.
#
# NOTE: average_sp (and therefore the terrain mask) is only defined over
# the SGP analysis sub-domain used elsewhere in this project -- NOT the
# full continental-US wind-plotting domain. Gridpoints outside that
# sub-domain (i.e. outside the black SGP box) are left unmasked since we
# have no surface-pressure information for them; masking is only applied
# where we actually know the local terrain.
# ======================================================================

HOME = os.path.expanduser("~")
MASTER_PATH = os.path.join(HOME, "master_w_sp_1979_2025_revised_smi_ape_zero_precip.pkl")
OUT_DIR = os.path.join(HOME, "sensitivity_analyses", "new_master_wind_check")
os.makedirs(OUT_DIR, exist_ok=True)

WARM_MONTHS = [5, 6, 7, 8, 9]
THRESHOLD = 20  # old fixed grid-point threshold
HOURS = [0, 3, 6, 9, 12, 15, 18, 21]
LEVEL_850_PA = 85000.0

SGP_LON_MIN, SGP_LON_MAX = -105, -95
SGP_LAT_MIN, SGP_LAT_MAX = 30, 39

# ----------------------------------------------------------------------
# STEP 1: classify dry-preferred / wet-preferred days on the NEW master,
# using the same fixed->20-grid-point, dry-XOR-wet logic as
# regime_threshold_sensitivity.py's classify()/daily_counts().
# ----------------------------------------------------------------------
def daily_counts(master_df):
    master_df = master_df.copy()
    master_df["date"] = pd.to_datetime(master_df["date"])
    n_domain = master_df[["latitude", "longitude"]].drop_duplicates().shape[0]
    dry = master_df.loc[master_df["dryape"] == True, ["date"]].copy()
    wet = master_df.loc[master_df["wetape"] == True, ["date"]].copy()
    dry["date_only"] = dry["date"].dt.normalize()
    wet["date_only"] = wet["date"].dt.normalize()
    dry_counts_raw = dry.groupby("date_only").size()
    wet_counts_raw = wet.groupby("date_only").size()
    candidate_days = pd.Index(sorted(master_df["date"].dt.normalize().unique()))
    dry_counts = dry_counts_raw.reindex(candidate_days, fill_value=0)
    wet_counts = wet_counts_raw.reindex(candidate_days, fill_value=0)
    return candidate_days, dry_counts, wet_counts, n_domain


def classify(dry_counts, wet_counts, threshold):
    dry_preferred = (dry_counts > threshold) & (wet_counts == 0)
    wet_preferred = (wet_counts > threshold) & (dry_counts == 0)
    return dry_preferred, wet_preferred


print(f"Loading new master: {MASTER_PATH}")
master = pd.read_pickle(MASTER_PATH)
candidate_days, dry_counts, wet_counts, n_domain = daily_counts(master)
print(f"  domain grid points: {n_domain}, candidate days: {len(candidate_days)}")

dry_preferred_mask, wet_preferred_mask = classify(dry_counts, wet_counts, THRESHOLD)
dry_days = candidate_days[dry_preferred_mask]
wet_days = candidate_days[wet_preferred_mask]
print(f"  dry-preferred days (>{THRESHOLD} grid pts, old method): {len(dry_days)}")
print(f"  wet-preferred days (>{THRESHOLD} grid pts, old method): {len(wet_days)}")
if len(dry_days) == 0 or len(wet_days) == 0:
    raise SystemExit("One of the regimes has zero qualifying days -- nothing to composite. Aborting.")

# ----------------------------------------------------------------------
# STEP 1b: per-gridpoint average_sp (static, averaged over all dates at
# that lat/lon -- same convention as era5_time_tendency_script_fast_
# terrain_masked.py). Used below to NaN out any wind grid cell where
# 850 hPa is below the local surface.
# ----------------------------------------------------------------------
if "average_sp" not in master.columns:
    raise ValueError("master is missing 'average_sp' -- cannot terrain-mask. Aborting.")
avg_sp_grid = master.groupby(["latitude", "longitude"], as_index=False)["average_sp"].mean()
n_below_ground = int((avg_sp_grid["average_sp"] < LEVEL_850_PA).sum())
print(f"  [check] {n_below_ground}/{len(avg_sp_grid)} SGP-domain gridpoints have average_sp < "
      f"{LEVEL_850_PA:.0f} Pa (850 hPa below ground) -- these will be masked out of the wind composites")

# ----------------------------------------------------------------------
# STEP 2: load 850 hPa winds (u, v), full 3-hourly record (NOT
# restricted to a single hour up front, since we need all 8 LST hours
# from the same loaded dataset) -- same file sources/merge logic as the
# production advection/convergence and geopotential/wind scripts.
# ----------------------------------------------------------------------
def load_winds_850_full():
    base_path = "/data/rong4/Data/ERA5/3hourly/quvw_US"
    years_old = [str(y) for y in range(1979, 2023)]
    new_uv_dir = os.path.expanduser("~/data/era5sgp/era5_ml_u_and_v_full_us_2022_2025")

    def get_files_yizhou(folder, component):
        files = glob.glob(os.path.join(base_path, folder, f"era5.{component}.*.nc"))
        return [f for f in files if any(y in os.path.basename(f) for y in years_old)]

    def list_nc_files(path):
        return sorted(glob.glob(os.path.join(os.path.expanduser(path), "*.nc")))

    def standardize_uv_dataset(ds):
        rename_map = {}
        if "valid_time" in ds.coords or "valid_time" in ds.dims:
            rename_map["valid_time"] = "time"
        if "pressure_level" in ds.coords or "pressure_level" in ds.dims:
            rename_map["pressure_level"] = "level"
        if rename_map:
            ds = ds.rename(rename_map)
        keep_vars = [v for v in ["u", "v"] if v in ds.data_vars]
        ds = ds[keep_vars]
        return ds.drop_vars("expver", errors="ignore")

    print("  Loading 1979-2022 winds...")
    u_files_old = get_files_yizhou("u_component_of_wind", "u_component_of_wind")
    v_files_old = get_files_yizhou("v_component_of_wind", "v_component_of_wind")
    uv_old = xr.open_mfdataset(u_files_old + v_files_old, combine="by_coords", chunks={"time": 24})
    uv_old = standardize_uv_dataset(uv_old)
    uv_old["time"] = uv_old["time"] - pd.Timedelta(hours=6)
    uv_old = uv_old.sel(level=850)
    uv_old = uv_old.where(
        (uv_old.time.dt.month.isin(WARM_MONTHS)) & (uv_old.time.dt.year.isin(range(1979, 2023))), drop=True
    )

    print("  Loading 2022-2025 winds...")
    new_files = list_nc_files(new_uv_dir)
    if len(new_files) == 0:
        raise FileNotFoundError(f"No .nc files found in {new_uv_dir}")
    uv_new = xr.open_mfdataset(new_files, combine="by_coords", chunks={"time": 24})
    uv_new = standardize_uv_dataset(uv_new)
    uv_new["time"] = uv_new["time"] - pd.Timedelta(hours=6)
    uv_new = uv_new.sel(level=850)
    uv_new = uv_new.where(
        (uv_new.time.dt.month.isin(WARM_MONTHS)) & (uv_new.time.dt.year.isin(range(2022, 2026))), drop=True
    )

    print("  Combining...")
    winds_full = xr.concat([uv_old, uv_new], dim="time", join="exact").sortby("time")
    t = pd.Index(winds_full.time.values)
    dupes = t.duplicated(keep="first")
    if dupes.any():
        winds_full = winds_full.isel(time=~xr.DataArray(dupes, dims="time"))
    return winds_full


print("Loading 850 hPa winds (slow -- opening decades of files)...")
winds_full = load_winds_850_full()

lons = winds_full["longitude"].values
lats = winds_full["latitude"].values

# ----------------------------------------------------------------------
# STEP 2b: build the below-ground mask on the WIND grid, by
# nearest-neighbor snapping each SGP-domain (lat, lon, average_sp) row
# onto the wind grid's lat/lon indices (avoids float-equality issues
# between the two grids even though they're nominally the same ERA5
# domain). Only marks cells actually inside the SGP sub-domain -- cells
# outside it are left unmasked (no surface-pressure info available there).
# ----------------------------------------------------------------------
def nearest_idx(arr, val):
    return int(np.argmin(np.abs(arr - val)))

below_ground_mask = np.zeros((len(lats), len(lons)), dtype=bool)
for _, row in avg_sp_grid.iterrows():
    if row["average_sp"] < LEVEL_850_PA:
        i = nearest_idx(lats, row["latitude"])
        j = nearest_idx(lons, row["longitude"])
        below_ground_mask[i, j] = True
print(f"  [check] {below_ground_mask.sum()} wind-grid cells marked below-ground "
      f"(850 hPa below local surface) and will be NaN'd out of every composite")

# ----------------------------------------------------------------------
# STEP 3: for each requested hour, select that hour's timestamps, match
# to dry/wet regime days by CALENDAR DAY (not exact timestamp -- most
# LST hours aren't at midnight), then composite-mean u/v, then apply the
# (time-invariant) below-ground mask.
# ----------------------------------------------------------------------
composites = {}
for hr in HOURS:
    print(f"Selecting/compositing hour {hr} LST...")
    ds_hr = winds_full.sel(time=winds_full.time.dt.hour == hr)
    day_index = pd.DatetimeIndex(ds_hr.time.values).normalize()

    dry_mask = day_index.isin(dry_days)
    wet_mask = day_index.isin(wet_days)
    n_dry_matched = int(dry_mask.sum())
    n_wet_matched = int(wet_mask.sum())
    print(f"  {hr} LST: matched {n_dry_matched}/{len(dry_days)} dry-preferred days, "
          f"{n_wet_matched}/{len(wet_days)} wet-preferred days with wind data available")

    # [check] which specific calendar days are missing at this hour, and
    # whether they cluster at warm-season boundaries vs. being scattered
    # across many different years/dates (which would point to a real gap
    # in the raw ERA5 archive instead).
    matched_days_this_hour = set(day_index)
    missing_dry = sorted(set(dry_days) - matched_days_this_hour)
    missing_wet = sorted(set(wet_days) - matched_days_this_hour)
    if missing_dry:
        print(f"    [info] {len(missing_dry)} dry-preferred day(s) missing at {hr} LST: "
              f"{missing_dry[:15]}{' ...' if len(missing_dry) > 15 else ''}")
    if missing_wet:
        print(f"    [info] {len(missing_wet)} wet-preferred day(s) missing at {hr} LST: "
              f"{missing_wet[:15]}{' ...' if len(missing_wet) > 15 else ''}")

    u_dry = ds_hr["u"].isel(time=np.where(dry_mask)[0]).mean(dim="time").compute().values.copy()
    v_dry = ds_hr["v"].isel(time=np.where(dry_mask)[0]).mean(dim="time").compute().values.copy()
    u_wet = ds_hr["u"].isel(time=np.where(wet_mask)[0]).mean(dim="time").compute().values.copy()
    v_wet = ds_hr["v"].isel(time=np.where(wet_mask)[0]).mean(dim="time").compute().values.copy()

    # apply the below-ground terrain mask (time-invariant, so masking
    # post-composite is equivalent to masking every timestep beforehand)
    u_dry[below_ground_mask] = np.nan
    v_dry[below_ground_mask] = np.nan
    u_wet[below_ground_mask] = np.nan
    v_wet[below_ground_mask] = np.nan

    composites[hr] = {
        "dry": (u_dry, v_dry, np.sqrt(u_dry ** 2 + v_dry ** 2), n_dry_matched),
        "wet": (u_wet, v_wet, np.sqrt(u_wet ** 2 + v_wet ** 2), n_wet_matched),
    }

# ----------------------------------------------------------------------
# CACHE -- save the composite arrays (plain numpy) so the paired
# Jupyter cell (wind_composite_new_master_plotting_cell.py) can reload
# and re-plot without repeating the slow decades-of-files load above.
# ----------------------------------------------------------------------
import pickle as _pickle

cache_data = {
    "hours": HOURS,
    "threshold": THRESHOLD,
    "n_dry_days": len(dry_days),
    "n_wet_days": len(wet_days),
    "lons": lons,
    "lats": lats,
    "terrain_masked": True,
    "level_850_pa": LEVEL_850_PA,
    "composites": {
        hr: {
            cat: {
                "u": composites[hr][cat][0],
                "v": composites[hr][cat][1],
                "wind_speed": composites[hr][cat][2],
                "n_matched": composites[hr][cat][3],
            }
            for cat in ("dry", "wet")
        }
        for hr in HOURS
    },
}
cache_path = os.path.join(OUT_DIR, "wind_composite_new_master_20gridpt_all_hours_terrain_masked_cache.pkl")
with open(cache_path, "wb") as f:
    _pickle.dump(cache_data, f)
print(f"Saved composite cache: {cache_path}")

# ----------------------------------------------------------------------
# STEP 4: plot -- same conventions as the existing wind composite
# figures (quiver, cmap viridis, fixed norm vmin=0/vmax=15), one row per
# hour, one colorbar per row.
# ----------------------------------------------------------------------
def _add_map_features(ax):
    ax.add_feature(cfeature.COASTLINE, linewidth=1.0)
    ax.add_feature(cfeature.BORDERS, linestyle=":", linewidth=0.8)
    ax.add_feature(cfeature.STATES, linestyle="--", edgecolor="black", linewidth=0.5)


def _add_sgp_box(ax):
    box = Rectangle(
        (SGP_LON_MIN, SGP_LAT_MIN), SGP_LON_MAX - SGP_LON_MIN, SGP_LAT_MAX - SGP_LAT_MIN,
        linewidth=2, edgecolor="black", facecolor="none", transform=ccrs.PlateCarree(),
    )
    ax.add_patch(box)


def _add_gridlines(ax, fontsize=10):
    gl = ax.gridlines(draw_labels=True, linestyle="--", alpha=0.5)
    gl.top_labels = False
    gl.right_labels = False
    gl.xlabel_style = {"size": fontsize}
    gl.ylabel_style = {"size": fontsize}


cmap = cm.viridis
norm = mcolors.Normalize(vmin=0, vmax=15)
quiver_step = 4

lon_grid, lat_grid = np.meshgrid(lons, lats)
lon_min, lon_max = np.min(lons), np.max(lons)
lat_min, lat_max = np.min(lats), np.max(lats)

n_rows = len(HOURS)
fig = plt.figure(figsize=(11.6, 2.6 * n_rows))
gs = GridSpec(n_rows, 3, width_ratios=[1, 1, 0.045], wspace=0.12, hspace=0.5, figure=fig)
panel_labels = [chr(ord("a") + i) for i in range(2 * n_rows)]
label_idx = 0

for row, hr in enumerate(HOURS):
    for col, cat in enumerate(["dry", "wet"]):
        ax = fig.add_subplot(gs[row, col], projection=ccrs.PlateCarree())
        u_comp, v_comp, wind_speed, n_matched = composites[hr][cat]
        ax.set_extent([lon_min, lon_max, lat_min, lat_max - 5], crs=ccrs.PlateCarree())
        u_sub = u_comp[::quiver_step, ::quiver_step]
        v_sub = v_comp[::quiver_step, ::quiver_step]
        ws_sub = wind_speed[::quiver_step, ::quiver_step]
        lon_sub = lon_grid[::quiver_step, ::quiver_step]
        lat_sub = lat_grid[::quiver_step, ::quiver_step]
        ax.quiver(
            lon_sub, lat_sub, u_sub, v_sub, ws_sub,
            transform=ccrs.PlateCarree(), scale=200, width=0.003, cmap=cmap, norm=norm,
        )
        _add_map_features(ax)
        _add_gridlines(ax, fontsize=10)
        _add_sgp_box(ax)
        ax.set_title(f"{hr} LST -- {cat} (N={n_matched})", fontsize=10)
        ax.text(0.02, 0.98, f"({panel_labels[label_idx]})", transform=ax.transAxes,
                ha="left", va="top", fontweight="bold", fontsize=10)
        label_idx += 1
    cax = fig.add_subplot(gs[row, 2])
    cbar = fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="vertical")
    cbar.ax.tick_params(labelsize=8)
    if row == n_rows // 2:
        cbar.set_label("m/s", fontsize=10, labelpad=8, rotation=90)

fig.suptitle(
    "850 hPa Composite Horizontal Wind -- NEW master, old (>20 grid pt) regime classification\n"
    "(terrain-masked: gridpoints where 850 hPa is below ground are excluded)",
    fontsize=13,
)
save_path = os.path.join(OUT_DIR, "wind_composite_new_master_20gridpt_all_hours_terrain_masked.png")
fig.savefig(save_path, dpi=200, bbox_inches="tight")
print(f"\nSaved: {save_path}")