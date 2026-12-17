import os
import numpy as np
import xarray as xr

# Counts how many ARM/Oklahoma Mesonet VWC readings the 0-0.55 m3/m3 range
# screen in compare_era5_vwc_vs_arm_domain_wide.py removes, using the same
# file selection (May-Sep 2001-2019), the same 6-12 LST window indices, and
# the same in-domain station box. Read-only; writes nothing.

ARM_DIR = "/data/rong1/climate_fu/Data/DOEARM/sgp/okmsoilX1"
SGP_LON_MIN, SGP_LON_MAX = -105, -95
SGP_LAT_MIN, SGP_LAT_MAX = 30, 39
ARM_WINDOW_START_IDX, ARM_WINDOW_END_IDX = 24, 36
DEPTHS = (5, 25)
VWC_VALID_MIN, VWC_VALID_MAX = 0.0, 0.55

files = []
for fname in sorted(os.listdir(ARM_DIR)):
    if not (fname.startswith("sgpokmsoilX1") and fname.endswith(".nc")):
        continue
    ymd = fname.split(".")[2]
    if len(ymd) != 8:
        continue
    year, month = int(ymd[:4]), int(ymd[4:6])
    if 5 <= month <= 9 and 2000 < year < 2020:
        files.append(fname)
print(f"{len(files)} warm-season files")

counts = {d: {"finite": 0, "below_min": 0, "above_max": 0, "in_range": 0} for d in DEPTHS}
above_values = {d: [] for d in DEPTHS}

for k, fname in enumerate(files):
    ds = xr.open_dataset(os.path.join(ARM_DIR, fname))
    try:
        if ds.sizes.get("time", 0) <= ARM_WINDOW_END_IDX:
            continue
        lat = ds["lat"].values
        lon = ds["lon"].values
        in_dom = (lat >= SGP_LAT_MIN) & (lat <= SGP_LAT_MAX) & (lon >= SGP_LON_MIN) & (lon <= SGP_LON_MAX)
        if not in_dom.any():
            continue
        win = ds["volumetric_water_content"].isel(time=slice(ARM_WINDOW_START_IDX, ARM_WINDOW_END_IDX + 1))
        for d in DEPTHS:
            arr = win.sel(depth=d).values[:, in_dom].astype(float).ravel()
            arr = arr[np.isfinite(arr)]
            counts[d]["finite"] += arr.size
            below = arr < VWC_VALID_MIN
            above = arr > VWC_VALID_MAX
            counts[d]["below_min"] += int(below.sum())
            counts[d]["above_max"] += int(above.sum())
            counts[d]["in_range"] += int((~below & ~above).sum())
            if above.any():
                above_values[d].extend(arr[above].tolist())
    finally:
        ds.close()
    if (k + 1) % 500 == 0:
        print(f"  {k + 1}/{len(files)} files")

print("\n6-12 LST readings at in-domain stations (finite values only):")
for d in DEPTHS:
    c = counts[d]
    print(f"  {d} cm: {c['finite']:,} finite | below 0: {c['below_min']:,} ({100 * c['below_min'] / max(c['finite'], 1):.3f}%) | "
          f"above 0.55: {c['above_max']:,} ({100 * c['above_max'] / max(c['finite'], 1):.3f}%) | in range: {c['in_range']:,}")
    if above_values[d]:
        v = np.array(above_values[d])
        print(f"      values above 0.55: min {v.min():.3f}, median {np.median(v):.3f}, max {v.max():.3f}; "
              f"share between 0.55 and 0.60: {100 * np.mean(v <= 0.60):.1f}%")