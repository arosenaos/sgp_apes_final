import os
import glob
import pickle
import numpy as np
import pandas as pd
import xarray as xr
from haversine import haversine

# ======================================================================
# DOMAIN-WIDE extension of compare_era5_raw_vwc_vs_arm_observed.py.
#
# The single-cluster version only validates ERA5 within 50 km of the SGP
# Central Facility -- ~16 of the study domain's 1,517 ERA5 grid points
# (~1%). This script uses ALL Oklahoma Mesonet stations in the ARM
# sgpokmsoilX1 files (statewide -- no new data download needed, we were
# just discarding most of them via the 50 km filter), restricted to
# those that fall inside the paper's own SGP domain box
# (lon [-105,-95], lat [30,39]). Each qualifying station is matched to
# ITS OWN nearest ERA5 gridpoint (not a single shared anchor point), so
# this tests whether ERA5's soil moisture skill holds across a much
# wider swath of the domain, not just at one favorable site.
#
# Oklahoma's own extent doesn't cover the full domain box (no OKM
# stations in the southern TX or northern KS/NE portions), so this still
# won't be 100% domain coverage -- the actual achieved coverage is
# computed and printed below rather than assumed.
#
# IMPORTANT: the ARM/OKM station network is NOT static across the
# 2001-2019 record (station count and order vary file to file -- 114 in
# one file, 127 in another). `station_number` is a real station-ID
# coordinate, not a stable positional index. So this script:
#   (a) builds a canonical station registry by scanning several files
#       spread across the record (first, ~25%, 50%, 75%, last) and
#       deduplicating by the actual station_number ID value;
#   (b) filters that registry to the domain box;
#   (c) in the main per-file ARM extraction loop, builds a LOCAL
#       station_number -> local-array-index mapping for each individual
#       file, and simply skips any target station absent from a given
#       file for that day -- no assumption of positional alignment
#       across files.
#
# Same 6-12 LST window, same 0.25/0.75 depth-thickness weighting, same
# point-vs-layer-average caveat as the single-cluster script. Reports:
#   POOLED metrics: all station-days treated as one sample (parallels
#     the single-cluster script's own reporting).
#   PER-STATION metrics: Pearson r/RMSE computed separately for each
#     station's own time series, then summarized as a distribution --
#     this is the new information the single-cluster version couldn't
#     provide: does skill hold everywhere, or only near the CF?
#   TERTIARY classification check: uses each station's OWN local soil
#     type (not one shared theta_pwp/theta_cap), since soil texture
#     varies across the domain.
# ======================================================================

HOME = os.path.expanduser("~")
SGP_LON_MIN, SGP_LON_MAX = -105, -95
SGP_LAT_MIN, SGP_LAT_MAX = 30, 39

ARM_DIR = "../../data/rong1/climate_fu/Data/DOEARM/sgp/okmsoilX1"
SM_LAYER1_PATH = os.path.join(HOME, "data", "era5sgp", "era5_sl_sm_layer1_full_sgp")
SM_LAYER2_PATH = os.path.join(HOME, "data", "era5sgp", "era5_sl_sm_layer2_full_sgp")
SOIL_TYPE_PATH = os.path.join(HOME, "data", "era5sgp", "era5_sl_soil_type_full_sgp")

OUT_DIR = os.path.join(HOME, "sensitivity_analyses", "independent_soil_moisture_validation_domain_wide")
os.makedirs(OUT_DIR, exist_ok=True)

YEARS = range(2001, 2020)
WARM_MONTHS = [5, 6, 7, 8, 9]
LST_HOUR_MIN, LST_HOUR_MAX = 6, 12
ARM_WINDOW_START_IDX = 24
ARM_WINDOW_END_IDX = 36

LAYER1_THICKNESS_CM, LAYER2_THICKNESS_CM = 7.0, 21.0
TOTAL_THICKNESS_CM = LAYER1_THICKNESS_CM + LAYER2_THICKNESS_CM
WEIGHT_LAYER1 = LAYER1_THICKNESS_CM / TOTAL_THICKNESS_CM
WEIGHT_LAYER2 = LAYER2_THICKNESS_CM / TOTAL_THICKNESS_CM
ARM_DEPTH_SHALLOW, ARM_DEPTH_DEEP = 5, 25

VWC_VALID_MIN, VWC_VALID_MAX = 0.0, 0.55

THETA_CAP_LOOKUP = {1: 0.244, 2: 0.347, 3: 0.383, 4: 0.448, 5: 0.541, 6: 0.663}
THETA_PWP_LOOKUP = {1: 0.059, 2: 0.151, 3: 0.133, 4: 0.279, 5: 0.335, 6: 0.267}
SMI_DRY_THRESH, SMI_WET_THRESH = 0.30, 0.70
MIN_DAYS_FOR_PER_STATION_METRIC = 30  # don't trust a per-station r from a handful of days
STATION_POSITION_DRIFT_TOL_DEG = 0.01  # ~1km; larger than this across files is worth flagging


def classify_smi(smi):
    return np.where(smi <= SMI_DRY_THRESH, "dry", np.where(smi >= SMI_WET_THRESH, "wet", "moderate"))


def agreement_metrics(a, b):
    """a=ARM (reference), b=ERA5. Pearson r, Spearman r, bias, MAE, RMSE, ubRMSD."""
    diff = b - a
    pearson_r = a.corr(b, method="pearson") if len(a) > 1 else np.nan
    spearman_r = a.corr(b, method="spearman") if len(a) > 1 else np.nan
    bias = diff.mean()
    mae = diff.abs().mean()
    rmse = np.sqrt((diff ** 2).mean())
    ubrmsd = np.sqrt(max(rmse ** 2 - bias ** 2, 0.0))
    return {"pearson_r": pearson_r, "spearman_r": spearman_r, "bias": bias,
            "mae": mae, "rmse": rmse, "ubrmsd": ubrmsd, "n": len(a)}


def print_agreement(label, m):
    print(f"{label}: Pearson r = {m['pearson_r']:.3f}, Spearman r = {m['spearman_r']:.3f}, n={m['n']}")
    print(f"    bias(ERA5-ARM) = {m['bias']:+.4f} m3/m3, MAE = {m['mae']:.4f} m3/m3, "
          f"RMSE = {m['rmse']:.4f} m3/m3, ubRMSD = {m['ubrmsd']:.4f} m3/m3")


# ----------------------------------------------------------------------
# STEP 0: which ARM files qualify (warm season, 2001-2019) -- same filter
# as the single-cluster script.
# ----------------------------------------------------------------------
print(f"Scanning ARM files under {ARM_DIR} ...")
all_files = [f for f in os.listdir(ARM_DIR) if f.endswith(".nc")]
filtered_files = []
for fname in all_files:
    if not fname.startswith("sgpokmsoilX1"):
        continue
    year_month_day = fname.split(".")[2]
    if len(year_month_day) != 8:
        continue
    year, month = int(year_month_day[0:4]), int(year_month_day[4:6])
    if 5 <= month <= 9 and 2000 < year < 2020:
        filtered_files.append(fname)
filtered_files = sorted(filtered_files)
print(f"  {len(filtered_files)} warm-season (2001-2019) daily files matched")
if not filtered_files:
    raise FileNotFoundError("No matching ARM files found -- check ARM_DIR and filename convention.")

# ----------------------------------------------------------------------
# STEP 0b: canonical station registry. The station network is NOT
# static across the record (confirmed: 114 stations in an early file,
# 127 in a mid-record file), so we can't just take positions from one
# file. Instead, sample several files spread across the record and
# build a station_number(real ID) -> (lat, lon) registry, deduplicated
# by the actual ID value. Any ID whose position drifts across files by
# more than STATION_POSITION_DRIFT_TOL_DEG gets flagged.
# ----------------------------------------------------------------------
sample_positions = sorted(set([
    0,
    len(filtered_files) // 4,
    len(filtered_files) // 2,
    (3 * len(filtered_files)) // 4,
    len(filtered_files) - 1,
]))
sample_files = [filtered_files[i] for i in sample_positions]
print(f"\nBuilding canonical station registry from {len(sample_files)} files spread across the record "
      f"(indices {sample_positions} of {len(filtered_files)})...")

registry = {}  # station_number (real ID) -> (lat, lon)
n_drift_flags = 0
for fname in sample_files:
    ds = xr.open_dataset(os.path.join(ARM_DIR, fname))
    try:
        station_ids = ds["station_number"].values
        lats = ds["lat"].values
        lons = ds["lon"].values
    finally:
        ds.close()
    for sid, lat, lon in zip(station_ids, lats, lons):
        sid = int(sid)
        if sid in registry:
            prev_lat, prev_lon = registry[sid]
            if abs(lat - prev_lat) > STATION_POSITION_DRIFT_TOL_DEG or abs(lon - prev_lon) > STATION_POSITION_DRIFT_TOL_DEG:
                n_drift_flags += 1
                print(f"  [WARNING] station_number={sid} position shifted across files: "
                      f"({prev_lat:.4f},{prev_lon:.4f}) -> ({lat:.4f},{lon:.4f})")
        else:
            registry[sid] = (float(lat), float(lon))
    print(f"  {fname}: {len(station_ids)} stations, registry now has {len(registry)} distinct IDs")

if n_drift_flags == 0:
    print(f"  no position drift detected for any repeated station ID (tol={STATION_POSITION_DRIFT_TOL_DEG} deg)")

station_number_all = np.array(sorted(registry.keys()))
station_lat_all = np.array([registry[sid][0] for sid in station_number_all])
station_lon_all = np.array([registry[sid][1] for sid in station_number_all])
n_stations_total = len(station_number_all)
print(f"  canonical registry: {n_stations_total} distinct station IDs seen across the {len(sample_files)} sampled files "
      f"(this is a lower bound on the true all-time roster since only 5 files were sampled)")

# ----------------------------------------------------------------------
# STEP 0c: restrict to stations inside the paper's own SGP domain box.
# ----------------------------------------------------------------------
in_domain_mask = (
    (station_lat_all >= SGP_LAT_MIN) & (station_lat_all <= SGP_LAT_MAX)
    & (station_lon_all >= SGP_LON_MIN) & (station_lon_all <= SGP_LON_MAX)
)
domain_station_ids = station_number_all[in_domain_mask]
domain_station_lat = station_lat_all[in_domain_mask]
domain_station_lon = station_lon_all[in_domain_mask]
n_stations_in_domain = len(domain_station_ids)
# station_pos = position within these domain-filtered arrays (0..n-1) -- this is the
# stable positional index used for merges below; it has nothing to do with any
# individual file's own array ordering.
station_pos_of_id = {int(sid): pos for pos, sid in enumerate(domain_station_ids)}
print(f"\n{n_stations_in_domain} of {n_stations_total} ARM/OKM stations fall inside the SGP domain box "
      f"(lon [{SGP_LON_MIN},{SGP_LON_MAX}], lat [{SGP_LAT_MIN},{SGP_LAT_MAX}])")
if n_stations_in_domain == 0:
    raise ValueError("No ARM stations fall inside the domain box -- check bounds/units.")

# ----------------------------------------------------------------------
# STEP 1: ERA5 domain grid + per-station nearest-gridpoint matching.
# ----------------------------------------------------------------------
print("\nLoading ERA5 soil type (domain grid + per-station soil type for TERTIARY check)...")
st_files = []
for y in YEARS:
    st_files.extend(glob.glob(os.path.join(SOIL_TYPE_PATH, f"ERA5_{y}-*.nc")))
st_files = sorted(st_files)
if not st_files:
    raise FileNotFoundError(f"No soil type files found under {SOIL_TYPE_PATH}")
all_st = xr.open_mfdataset(st_files, combine="by_coords")
all_st["valid_time"] = all_st["valid_time"] - pd.Timedelta(hours=6)

lat_all = all_st["latitude"].values
lon_all = all_st["longitude"].values

lat_in_box = lat_all[(lat_all >= SGP_LAT_MIN) & (lat_all <= SGP_LAT_MAX)]
lon_in_box = lon_all[(lon_all >= SGP_LON_MIN) & (lon_all <= SGP_LON_MAX)]
n_domain_points = len(lat_in_box) * len(lon_in_box)
print(f"  [check] ERA5 grid within the domain box: {len(lat_in_box)} lat x {len(lon_in_box)} lon = "
      f"{n_domain_points} points (expected ~1,517 to match the paper's own domain)")

nearest_ilat = np.array([int(np.argmin(np.abs(lat_all - domain_station_lat[i]))) for i in range(n_stations_in_domain)])
nearest_ilon = np.array([int(np.argmin(np.abs(lon_all - domain_station_lon[i]))) for i in range(n_stations_in_domain)])
n_unique_gridpoints = len(set(zip(nearest_ilat.tolist(), nearest_ilon.tolist())))
coverage_pct = 100 * n_unique_gridpoints / n_domain_points
print(f"  {n_stations_in_domain} in-domain stations map to {n_unique_gridpoints} distinct ERA5 gridpoints "
      f"({coverage_pct:.2f}% of the {n_domain_points}-point domain)")

slt_full = all_st["slt"]
slt_2d = slt_full.isel(valid_time=0).values if "valid_time" in slt_full.dims else slt_full.values
station_soil_type = np.array([int(slt_2d[ilat, ilon]) for ilat, ilon in zip(nearest_ilat, nearest_ilon)])
station_theta_cap = np.array([THETA_CAP_LOOKUP.get(st, np.nan) for st in station_soil_type])
station_theta_pwp = np.array([THETA_PWP_LOOKUP.get(st, np.nan) for st in station_soil_type])
n_no_theta = int(np.isnan(station_theta_cap).sum())
if n_no_theta > 0:
    print(f"  [info] {n_no_theta} station(s) map to a soil type with no theta_pwp/theta_cap lookup "
          f"(e.g. type 7) -- excluded from the TERTIARY classification check only.")

station_meta = pd.DataFrame({
    "station_pos": np.arange(n_stations_in_domain),
    "station_number": domain_station_ids,
    "station_lat": domain_station_lat,
    "station_lon": domain_station_lon,
    "soil_type": station_soil_type,
    "theta_pwp": station_theta_pwp,
    "theta_cap": station_theta_cap,
})

# ----------------------------------------------------------------------
# STEP 2: ERA5 side -- pull each station's own matched gridpoint's
# layer1/layer2 series in ONE vectorized xarray operation, then apply
# the same 6-12 LST window-mean as the single-cluster script.
# ----------------------------------------------------------------------
print("\nLoading ERA5 layer1/layer2 soil moisture...")
sm1_files, sm2_files = [], []
for y in YEARS:
    sm1_files.extend(glob.glob(os.path.join(SM_LAYER1_PATH, f"ERA5_sm_{y}_*.nc")))
    sm2_files.extend(glob.glob(os.path.join(SM_LAYER2_PATH, f"ERA5_sm_{y}_*.nc")))
sm1_files, sm2_files = sorted(sm1_files), sorted(sm2_files)
if not sm1_files or not sm2_files:
    raise FileNotFoundError("No layer1/layer2 soil moisture files found for the requested years.")

all_sm1 = xr.open_mfdataset(sm1_files, combine="by_coords")
all_sm2 = xr.open_mfdataset(sm2_files, combine="by_coords")
all_sm1["valid_time"] = all_sm1["valid_time"] - pd.Timedelta(hours=6)
all_sm2["valid_time"] = all_sm2["valid_time"] - pd.Timedelta(hours=6)

lat_idx_da = xr.DataArray(nearest_ilat, dims="station")
lon_idx_da = xr.DataArray(nearest_ilon, dims="station")
sm1_stations = all_sm1["swvl1"].isel(latitude=lat_idx_da, longitude=lon_idx_da)  # dims (valid_time, station)
sm2_stations = all_sm2["swvl2"].isel(latitude=lat_idx_da, longitude=lon_idx_da)


def compute_daily_window_mean_multi(da):
    da = da.where(
        (da.valid_time.dt.month.isin(WARM_MONTHS))
        & (da.valid_time.dt.year >= YEARS.start) & (da.valid_time.dt.year < YEARS.stop)
        & (da.valid_time.dt.hour >= LST_HOUR_MIN) & (da.valid_time.dt.hour <= LST_HOUR_MAX),
        drop=True,
    )
    da = da.assign_coords(date=da["valid_time"].dt.floor("D"))
    return da.groupby("date").mean(dim="valid_time").load()


print("  computing per-station 6-12 LST daily window means (this is the slow step)...")
sm1_daily_stations = compute_daily_window_mean_multi(sm1_stations)  # dims (date, station)
sm2_daily_stations = compute_daily_window_mean_multi(sm2_stations)
n_dates_era5 = sm1_daily_stations.sizes.get("date", 0)
print(f"  {n_dates_era5} dates x {n_stations_in_domain} stations")

dates_era5 = pd.to_datetime(sm1_daily_stations["date"].values)
era5_long = pd.DataFrame({
    "date": np.repeat(dates_era5, n_stations_in_domain),
    "station_pos": np.tile(np.arange(n_stations_in_domain), len(dates_era5)),
    "swvl1": sm1_daily_stations.values.flatten(),
    "swvl2": sm2_daily_stations.values.flatten(),
}).dropna(subset=["swvl1", "swvl2"])
print(f"  {len(era5_long):,} valid (date, station) ERA5 rows after dropping NaNs")

# ----------------------------------------------------------------------
# STEP 3: ARM side -- per-station 6-12 LST window mean at 5cm/25cm, for
# every in-domain station, every qualifying file. Each file has its OWN
# station_number array (varying count/order across the record), so we
# build a per-file local station_number -> local-index map and only
# pull the target domain stations that are actually present in that
# file, skipping the rest for that day rather than assuming fixed
# positional alignment across files.
# ----------------------------------------------------------------------
print("\nExtracting per-station ARM VWC (this is the other slow step -- "
      f"{len(filtered_files)} files x up to {n_stations_in_domain} stations)...")
arm_records = []
n_skipped_bad_time_index = 0
n_files_missing_all_targets = 0
station_presence_counts = np.zeros(n_stations_in_domain, dtype=int)
for fname in filtered_files:
    path = os.path.join(ARM_DIR, fname)
    ds = xr.open_dataset(path)
    try:
        if ds.sizes.get("time", 0) <= ARM_WINDOW_END_IDX:
            n_skipped_bad_time_index += 1
            continue

        file_station_ids = ds["station_number"].values.astype(int)
        id_to_local_idx = {int(sid): i for i, sid in enumerate(file_station_ids)}
        local_idx, domain_pos = [], []
        for sid, pos in station_pos_of_id.items():
            i = id_to_local_idx.get(sid)
            if i is not None:
                local_idx.append(i)
                domain_pos.append(pos)
        if not local_idx:
            n_files_missing_all_targets += 1
            continue
        local_idx = np.array(local_idx)
        domain_pos = np.array(domain_pos)
        station_presence_counts[domain_pos] += 1

        date = (pd.Timestamp(ds["time"].values[ARM_WINDOW_START_IDX]) - pd.Timedelta(hours=6)).normalize()

        vwc_window = ds["volumetric_water_content"].isel(
            time=slice(ARM_WINDOW_START_IDX, ARM_WINDOW_END_IDX + 1)
        )
        vwc_shallow_t = vwc_window.sel(depth=ARM_DEPTH_SHALLOW).values  # (n_time_in_window, n_station_this_file)
        vwc_deep_t = vwc_window.sel(depth=ARM_DEPTH_DEEP).values

        for arr in (vwc_shallow_t, vwc_deep_t):
            bad = (arr < VWC_VALID_MIN) | (arr > VWC_VALID_MAX)
            arr[bad] = np.nan

        mean_shallow = np.nanmean(vwc_shallow_t[:, local_idx], axis=0)  # (n_targets_present_this_file,)
        mean_deep = np.nanmean(vwc_deep_t[:, local_idx], axis=0)

        valid = ~(np.isnan(mean_shallow) | np.isnan(mean_deep))
        for k in np.where(valid)[0]:
            arm_records.append({
                "date": date, "station_pos": int(domain_pos[k]),
                "vwc_5cm": mean_shallow[k], "vwc_25cm": mean_deep[k],
            })
    finally:
        ds.close()

print(f"  skipped {n_skipped_bad_time_index} file(s) without a full time index through the window")
print(f"  skipped {n_files_missing_all_targets} file(s) containing none of the {n_stations_in_domain} target domain stations")
n_never_present = int((station_presence_counts == 0).sum())
if n_never_present > 0:
    print(f"  [info] {n_never_present} of {n_stations_in_domain} domain stations were never found in any file "
          f"(present only in a sampled registry file that itself may have been mid-record-only, or a station ID "
          f"that dropped out of the network) -- these simply won't appear in the merged data below.")

arm_long = pd.DataFrame(arm_records)
arm_long["vwc_combined"] = WEIGHT_LAYER1 * arm_long["vwc_5cm"] + WEIGHT_LAYER2 * arm_long["vwc_25cm"]
print(f"  {len(arm_long):,} valid (date, station) ARM rows")

# ----------------------------------------------------------------------
# STEP 4: merge on (date, station_pos), attach station metadata.
# ----------------------------------------------------------------------
merged_long = arm_long.merge(era5_long, on=["date", "station_pos"], how="inner")
merged_long["vwc_combined_era5"] = WEIGHT_LAYER1 * merged_long["swvl1"] + WEIGHT_LAYER2 * merged_long["swvl2"]
merged_long = merged_long.merge(station_meta, on="station_pos", how="left")
print(f"\nMatched (date, station) rows: {len(merged_long):,} "
      f"across {merged_long['station_pos'].nunique()} stations")

# ----------------------------------------------------------------------
# STEP 5: POOLED metrics (all station-days as one sample).
# ----------------------------------------------------------------------
print("\n=== POOLED (all in-domain station-days combined) ===")
m_shallow_pooled = agreement_metrics(merged_long["vwc_5cm"], merged_long["swvl1"])
print_agreement("5cm vs. layer1 (0-7cm)", m_shallow_pooled)
m_deep_pooled = agreement_metrics(merged_long["vwc_25cm"], merged_long["swvl2"])
print_agreement("25cm vs. layer2 (7-28cm)", m_deep_pooled)
m_combined_pooled = agreement_metrics(merged_long["vwc_combined"], merged_long["vwc_combined_era5"])
print_agreement("Combined VWC (0.25/0.75-weighted)", m_combined_pooled)

# ----------------------------------------------------------------------
# STEP 6: PER-STATION metrics -- does skill hold everywhere, or only
# near the CF? Summarized as a distribution across stations.
# ----------------------------------------------------------------------
print(f"\n=== PER-STATION (>= {MIN_DAYS_FOR_PER_STATION_METRIC} days required) ===")
station_rows = []
for station_pos, grp in merged_long.groupby("station_pos"):
    if len(grp) < MIN_DAYS_FOR_PER_STATION_METRIC:
        continue
    m = agreement_metrics(grp["vwc_combined"], grp["vwc_combined_era5"])
    meta_row = station_meta[station_meta["station_pos"] == station_pos].iloc[0]
    station_rows.append({
        "station_pos": station_pos, "lat": meta_row["station_lat"], "lon": meta_row["station_lon"],
        "n_days": len(grp), "pearson_r": m["pearson_r"], "rmse": m["rmse"], "bias": m["bias"],
    })
station_metrics_df = pd.DataFrame(station_rows)
n_stations_with_metric = len(station_metrics_df)
print(f"{n_stations_with_metric} of {n_stations_in_domain} in-domain stations have >= "
      f"{MIN_DAYS_FOR_PER_STATION_METRIC} matched days")
if n_stations_with_metric > 0:
    print(station_metrics_df["pearson_r"].describe().to_string())
    print(f"\nStations with weakest agreement (bottom 5 by Pearson r):")
    print(station_metrics_df.nsmallest(5, "pearson_r")[["station_pos", "lat", "lon", "n_days", "pearson_r", "rmse"]]
          .to_string(index=False))
    print(f"\nStations with strongest agreement (top 5 by Pearson r):")
    print(station_metrics_df.nlargest(5, "pearson_r")[["station_pos", "lat", "lon", "n_days", "pearson_r", "rmse"]]
          .to_string(index=False))

# ----------------------------------------------------------------------
# STEP 7: TERTIARY -- SMI-equivalent classification, using each
# station's OWN local soil type (not one shared theta_pwp/theta_cap).
# ----------------------------------------------------------------------
print(f"\n=== TERTIARY: SMI-equivalent classification agreement "
      f"(dry<={SMI_DRY_THRESH}, wet>={SMI_WET_THRESH}), per-station soil type ===")
valid_theta = merged_long["theta_pwp"].notna() & merged_long["theta_cap"].notna()
n_dropped_theta = int((~valid_theta).sum())
if n_dropped_theta > 0:
    print(f"  dropping {n_dropped_theta:,} rows with no theta_pwp/theta_cap lookup for their soil type")
class_df = merged_long[valid_theta].copy()
class_df["smi_arm"] = (class_df["vwc_combined"] - class_df["theta_pwp"]) / (class_df["theta_cap"] - class_df["theta_pwp"])
class_df["smi_era5"] = (class_df["vwc_combined_era5"] - class_df["theta_pwp"]) / (class_df["theta_cap"] - class_df["theta_pwp"])
class_df["class_arm"] = classify_smi(class_df["smi_arm"])
class_df["class_era5"] = classify_smi(class_df["smi_era5"])
confusion_domain = pd.crosstab(class_df["class_arm"], class_df["class_era5"],
                                rownames=["ARM (observed, proxy SMI)"], colnames=["ERA5 (proxy SMI)"])
print(confusion_domain.to_string())
agreement_pct_domain = (class_df["class_arm"] == class_df["class_era5"]).mean() * 100
print(f"Overall exact-category agreement: {agreement_pct_domain:.1f}% of {len(class_df):,} station-days")

# ----------------------------------------------------------------------
# STEP 8: save a self-contained plotdata bundle.
# ----------------------------------------------------------------------
plot_bundle = {
    "merged_long": merged_long,
    "station_metrics": station_metrics_df,
    "station_meta": station_meta,
    "metadata": {
        "sgp_lon_min": SGP_LON_MIN, "sgp_lon_max": SGP_LON_MAX,
        "sgp_lat_min": SGP_LAT_MIN, "sgp_lat_max": SGP_LAT_MAX,
        "n_stations_total": n_stations_total,
        "n_stations_in_domain": n_stations_in_domain,
        "n_domain_points": n_domain_points,
        "n_unique_gridpoints": n_unique_gridpoints,
        "coverage_pct": coverage_pct,
        "weight_layer1": WEIGHT_LAYER1, "weight_layer2": WEIGHT_LAYER2,
        "smi_dry_thresh": SMI_DRY_THRESH, "smi_wet_thresh": SMI_WET_THRESH,
        "min_days_for_per_station_metric": MIN_DAYS_FOR_PER_STATION_METRIC,
        "station_registry_sample_file_count": len(sample_files),
    },
    "metrics": {
        "pooled_shallow": m_shallow_pooled,
        "pooled_deep": m_deep_pooled,
        "pooled_combined": m_combined_pooled,
        "classification_agreement_pct": agreement_pct_domain,
        "classification_confusion": confusion_domain,
    },
}
out_pkl = os.path.join(OUT_DIR, "era5_vwc_vs_arm_domain_wide_plotdata.pkl")
with open(out_pkl, "wb") as f:
    pickle.dump(plot_bundle, f)
print(f"\nSaved plotdata bundle: {out_pkl}")
print("Done.")