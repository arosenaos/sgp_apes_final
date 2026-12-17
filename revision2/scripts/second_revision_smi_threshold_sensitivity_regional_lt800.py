import os
import glob
import pickle
import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter

# ======================================================================
# SECOND REVISION -- SMI THRESHOLD SENSITIVITY (Figure S6), REGIONAL
# CLASSIFICATION, LT 800-600 hPa, CALENDAR-DAY BLOCK BOOTSTRAP
#
# Updates figure1_smi_threshold_sensitivity_comparison.py in three ways:
#   1. The 5x5 / >=70% regional classification is applied separately for
#      EVERY threshold pair, because the regional filter depends on the
#      coupling flags, which change with the SMI thresholds. The filter is
#      the same as in apes_paper_revision2_clustering.ipynb (cell 3):
#        frac = uniform_filter(coupling & valid, 5, mode="constant")
#               / uniform_filter(valid, 5, mode="constant")
#        keep coupling / APE / control where frac >= 0.7
#      i.e. the fraction of VALID grid points in the 5x5 neighborhood
#      (center included; points outside the domain are not counted).
#   2. Humidity from the 800-600 hPa LT cache
#      (diurnal_q_df_terrain_masked_lt800.pkl).
#   3. Blocks are built from the full calendar (all May 1 - Sep 29 dates),
#      as in the current Figure 1 / Figure 3 scripts, not only from the
#      dates that appear in the categories.
#
# CHECK: the production thresholds (0.30 / 0.70) are run through the same
# filter code and must reproduce the saved regional master exactly
# (353,544 dry / 65,652 wet APEs; 2,702,197 dry / 984,735 wet coupling).
# The script aborts if they do not.
#
# Categories (unchanged): dry/wet APE = APE (with zero 0-6 LST precip) &
# regional coupling; dry/wet non-APE control = regional coupling & not APE
# & zero 0-6 LST precip.
#
# Outputs (refuses to overwrite):
#   ~/sensitivity_analyses/smi_threshold_figure1_comparison_regional_lt800/
#       sample_sizes.csv
#       plotdata.pkl
# Plot with the companion notebook cell (no figure is saved here).
# ======================================================================

HOME = os.path.expanduser("~")
CACHE_DIR = os.path.join(HOME, "sensitivity_analysis_cache")
DIURNAL_Q_CACHE = os.path.join(CACHE_DIR, "diurnal_q_df_terrain_masked_lt800.pkl")
DIURNAL_Q_CACHE_PARTS_DIR = os.path.join(CACHE_DIR, "diurnal_q_df_terrain_masked_lt800_parts")

PRODUCTION_MASTER_PATH = os.path.join(HOME, "master_1979_2025_revised_smi_ape_zero_precip.pkl")
PRODUCTION_REGIONAL_PATH = os.path.join(HOME, "master_1979_2025_revised_smi_ape_zero_precip_regional5x5_70.pkl")
VARIANT_OUTPUT_DIR = os.path.join(HOME, "sensitivity_analysis_outputs")

OUT_DIR = os.path.join(HOME, "sensitivity_analyses", "smi_threshold_figure1_comparison_regional_lt800")
N_PATH = os.path.join(OUT_DIR, "sample_sizes.csv")
PLOTDATA_PATH = os.path.join(OUT_DIR, "plotdata.pkl")
for p in (N_PATH, PLOTDATA_PATH):
    if os.path.exists(p):
        raise FileExistsError(f"{p} already exists -- rename or delete it first.")
os.makedirs(OUT_DIR, exist_ok=True)

WINDOW = 5
THRESH = 0.7
ZERO_EPS = 1e-6
BLOCK_LENGTH_DAYS = 6
N_BOOT = 1000
RANDOM_SEED = 0
N_HOURS = 8
KEYS = ["date", "_lat", "_lon"]

EXPECTED_PRODUCTION = {"dryape": 353544, "wetape": 65652, "drycoupling": 2702197, "wetcoupling": 984735}

THRESHOLD_VARIANTS = [
    {"label": "layer_1and2_025_075", "dry_thresh": 0.25, "wet_thresh": 0.75},
    {"label": "layer_1and2_035_065", "dry_thresh": 0.35, "wet_thresh": 0.65},
    {"label": "layer_1and2_02_08", "dry_thresh": 0.20, "wet_thresh": 0.80},
    {"label": "layer_1and2_03_06", "dry_thresh": 0.30, "wet_thresh": 0.60},
]
COLUMN_ORDER = ["production"] + [v["label"] for v in THRESHOLD_VARIANTS]
VAR_COLS = [("cwv", "diurnal_q"), ("bl", "diurnal_bl_q"), ("lt", "diurnal_lt_q")]


def add_keys(df):
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df["_lat"] = df["latitude"].round(2)
    df["_lon"] = df["longitude"].round(2)
    return df


def drop_sep30(df):
    return df[~((df["date"].dt.month == 9) & (df["date"].dt.day == 30))].copy()


# ======================================================================
# STEP 0: shared inputs
# ======================================================================
print("Loading production master (unfiltered, zero-precip-screened APE)...")
prod = pd.read_pickle(PRODUCTION_MASTER_PATH)
prod = drop_sep30(add_keys(prod))
prod = prod[KEYS + ["latitude", "longitude", "APE", "dryape", "wetape", "drycoupling", "wetcoupling", "precip_0_6"]]
for c in ["APE", "dryape", "wetape", "drycoupling", "wetcoupling", "precip_0_6"]:
    if c not in prod.columns:
        raise ValueError(f"production master missing '{c}'")
prod["zero_0_6"] = prod["precip_0_6"] <= ZERO_EPS
n_dupes = int(prod.duplicated(subset=KEYS).sum())
if n_dupes:
    raise ValueError(f"production master has {n_dupes} duplicate keys")
print(f"  rows: {len(prod):,}")

# grid and calendar shared by every variant
GRID_LATS = np.sort(prod["_lat"].unique())
GRID_LONS = np.sort(prod["_lon"].unique())
CAL_DATES = pd.DatetimeIndex(np.sort(prod["date"].unique()))
print(f"  grid {len(GRID_LATS)} x {len(GRID_LONS)}, {len(CAL_DATES):,} calendar days")
zero06 = prod[KEYS + ["zero_0_6"]].copy()


def regional_ok(df, cols):
    """Return {col: boolean Series aligned to df} = neighborhood fraction of
    VALID points meeting `col` >= THRESH (5x5, center included)."""
    di = CAL_DATES.get_indexer(df["date"])
    li = np.searchsorted(GRID_LATS, df["_lat"].values)
    lo = np.searchsorted(GRID_LONS, df["_lon"].values)
    if (di < 0).any():
        raise ValueError("dates outside the calendar")
    shape = (len(CAL_DATES), len(GRID_LATS), len(GRID_LONS))
    valid = np.zeros(shape, dtype=bool)
    valid[di, li, lo] = True
    out, fracs = {}, {}
    for col in cols:
        g = np.zeros(shape, dtype=bool)
        g[di, li, lo] = df[col].values.astype(bool)
        frac = np.full(shape, np.nan)
        # same operations, in the same order and precision, as the clustering
        # notebook (2-D filter per day; exact >= THRESH, no tolerance)
        for t in range(shape[0]):
            n_valid = uniform_filter(valid[t].astype(float), size=WINDOW, mode="constant")
            with np.errstate(invalid="ignore", divide="ignore"):
                frac[t] = uniform_filter((g[t] & valid[t]).astype(float), size=WINDOW, mode="constant") / n_valid
        out[col] = pd.Series(frac[di, li, lo] >= THRESH, index=df.index)
        fracs[col] = frac[di, li, lo]
    out["_frac"] = fracs
    out["_li_lo"] = (li, lo)
    return out


def classify(df, label):
    """df has APE (screened), drycoupling, wetcoupling, zero_0_6.
    Applies the regional filter and returns the four category masks."""
    ok = regional_ok(df, ["drycoupling", "wetcoupling"])
    dc = df["drycoupling"].astype(bool) & ok["drycoupling"]
    wc = df["wetcoupling"].astype(bool) & ok["wetcoupling"]
    ape = df["APE"].astype(bool)
    z = df["zero_0_6"].astype(bool)
    cats = {"dry": ape & dc, "wet": ape & wc, "dryc": ~ape & dc & z, "wetc": ~ape & wc & z}
    counts = {"drycoupling": int(dc.sum()), "wetcoupling": int(wc.sum()), **{k: int(v.sum()) for k, v in cats.items()}}
    print(f"  [{label}] regional counts: {counts}")
    classify.last_ok = ok
    return cats, counts


print("Loading diurnal humidity cache (LT 800-600 hPa)...")
if os.path.exists(DIURNAL_Q_CACHE):
    dq = pd.read_pickle(DIURNAL_Q_CACHE)
elif os.path.isdir(DIURNAL_Q_CACHE_PARTS_DIR):
    dq = pd.concat([pd.read_pickle(p) for p in sorted(glob.glob(os.path.join(DIURNAL_Q_CACHE_PARTS_DIR, "*.pkl")))], ignore_index=True)
else:
    raise FileNotFoundError("LT800 diurnal humidity cache not found")
dq = add_keys(dq)[KEYS + [c for _, c in VAR_COLS]]
if int(dq.duplicated(subset=KEYS).sum()):
    raise ValueError("duplicate keys in humidity cache")
DQ_ARR = {c: np.stack(dq[c].values).astype(float) for _, c in VAR_COLS}
DQ_INDEX = pd.MultiIndex.from_frame(dq[KEYS])
del dq

# calendar blocks (full record)
blocks = []
for y in sorted(CAL_DATES.year.unique()):
    idx = np.where(CAL_DATES.year == y)[0]
    for b in range(len(idx) // BLOCK_LENGTH_DAYS):
        blocks.append(idx[b * BLOCK_LENGTH_DAYS:(b + 1) * BLOCK_LENGTH_DAYS])
blocks = np.stack(blocks)
rng = np.random.default_rng(RANDOM_SEED)
MULTS = np.stack([np.bincount(blocks[rng.integers(0, len(blocks), size=len(blocks))].ravel(), minlength=len(CAL_DATES)) for _ in range(N_BOOT)]).astype(float)
print(f"  {len(blocks)} calendar blocks of {BLOCK_LENGTH_DAYS} days")


def composite_stats(df, cats, label):
    pos = DQ_INDEX.get_indexer(pd.MultiIndex.from_frame(df[KEYS]))
    di_all = CAL_DATES.get_indexer(df["date"])
    stats = {}
    for cat, mask in cats.items():
        m = mask.values
        p = pos[m]
        if (p < 0).any():
            raise ValueError(f"[{label}] {int((p < 0).sum())} '{cat}' grid-days missing from humidity cache")
        di = di_all[m]
        for var, col in VAR_COLS:
            x = DQ_ARR[col][p]
            ok = ~np.isnan(x)
            s = np.zeros((len(CAL_DATES), N_HOURS))
            c = np.zeros((len(CAL_DATES), N_HOURS))
            np.add.at(s, di, np.where(ok, x, 0.0))
            np.add.at(c, di, ok.astype(float))
            mean = s.sum(0) / c.sum(0)
            with np.errstate(invalid="ignore", divide="ignore"):
                reps = (MULTS @ s) / (MULTS @ c)
            lo, hi = np.nanpercentile(reps, [2.5, 97.5], axis=0)
            stats[(var, cat)] = (mean, lo, hi)
    return stats


# ======================================================================
# STEP 1: production -- must reproduce the saved regional master
# ======================================================================
print("\n=== production (0.30 / 0.70) ===")
cats, counts = classify(prod, "production")
reg = drop_sep30(add_keys(pd.read_pickle(PRODUCTION_REGIONAL_PATH)))[KEYS + ["dryape", "wetape", "drycoupling", "wetcoupling"]]
chk = prod[KEYS].assign(dry=cats["dry"].values, wet=cats["wet"].values).merge(reg, on=KEYS, how="left")
if len(chk) != len(prod):
    raise ValueError("[production] merge with saved regional master changed row count")
ok = classify.last_ok
li, lo = ok["_li_lo"]
edge = (li < 2) | (li > len(GRID_LATS) - 3) | (lo < 2) | (lo > len(GRID_LONS) - 3)
mismatch_total = 0
for cat, col, frac_key in (("dry", "dryape", "drycoupling"), ("wet", "wetape", "wetcoupling")):
    mine = chk[cat].values
    saved = chk[col].fillna(False).astype(bool).values
    extra = mine & ~saved
    missing = ~mine & saved
    mismatch_total += int(extra.sum() + missing.sum())
    if extra.any() or missing.any():
        fr = ok["_frac"][frac_key]
        print(f"  [diagnostic] {cat} APEs: {int(extra.sum()):,} kept here but not in saved master, {int(missing.sum()):,} the reverse")
        print(f"      share at domain edge (within 2 grid points): extra {edge[extra].mean():.2f}, missing {edge[missing].mean():.2f}")
        print(f"      neighborhood fraction of extra: {np.round(np.unique(np.round(fr[extra], 4))[:15], 4)}")
        print(f"      neighborhood fraction of missing: {np.round(np.unique(np.round(fr[missing], 4))[:15], 4)}")
if mismatch_total:
    raise ValueError("[production] grid-day flags differ from the saved regional master -- see diagnostics above; aborting.")
for k, v in EXPECTED_PRODUCTION.items():
    got = counts[k.replace("ape", "")] if k in ("dryape", "wetape") else counts[k]
    if got != v:
        raise ValueError(f"[production] {k} = {got:,}, expected {v:,} from the saved regional master -- aborting.")
del reg, chk, ok
classify.last_ok = None
print("  [check] production reproduces the saved regional master exactly.")

all_stats, all_n = {}, {}
all_stats["production"] = composite_stats(prod, cats, "production")
all_n["production"] = counts
del prod, cats

# ======================================================================
# STEP 2: threshold variants
# ======================================================================
for cfg in THRESHOLD_VARIANTS:
    label = cfg["label"]
    path = os.path.join(VARIANT_OUTPUT_DIR, label, f"master_{label}.pkl")
    print(f"\n=== {label} (dry < {cfg['dry_thresh']}, wet > {cfg['wet_thresh']}) ===")
    v = pd.read_pickle(path)
    for c in ["APE", "drycoupling", "wetcoupling"]:
        if c not in v.columns:
            raise ValueError(f"{path} missing '{c}'")
    v = drop_sep30(add_keys(v))[KEYS + ["APE", "drycoupling", "wetcoupling"]]
    if int(v.duplicated(subset=KEYS).sum()):
        raise ValueError(f"[{label}] duplicate keys")
    n0 = len(v)
    v = v.merge(zero06, on=KEYS, how="left")
    if len(v) != n0:
        raise ValueError(f"[{label}] merge changed row count")
    n_missing = int(v["zero_0_6"].isna().sum())
    if n_missing:
        print(f"  WARNING: {n_missing:,} rows without a 0-6 LST precip value (treated as nonzero)")
    v["zero_0_6"] = v["zero_0_6"].fillna(False).astype(bool)
    v["APE"] = v["APE"].astype(bool) & v["zero_0_6"]
    if (v["_lat"].nunique(), v["_lon"].nunique()) != (len(GRID_LATS), len(GRID_LONS)):
        raise ValueError(f"[{label}] grid differs from production")
    cats, counts = classify(v, label)
    classify.last_ok = None
    all_stats[label] = composite_stats(v, cats, label)
    all_n[label] = counts
    del v, cats

# ======================================================================
# SAVE
# ======================================================================
n_df = pd.DataFrame(all_n).T.loc[COLUMN_ORDER]
print("\n" + n_df.to_string())
n_df.to_csv(N_PATH)
with open(PLOTDATA_PATH, "wb") as f:
    pickle.dump({"hours": np.arange(0, 24, 3), "var_cols": VAR_COLS, "stats": all_stats, "point_n": all_n,
                 "column_order": COLUMN_ORDER, "thresholds": {"production": (0.30, 0.70), **{c["label"]: (c["dry_thresh"], c["wet_thresh"]) for c in THRESHOLD_VARIANTS}},
                 "window": WINDOW, "thresh": THRESH, "block_length_days": BLOCK_LENGTH_DAYS, "n_boot": N_BOOT}, f)
print(f"\nSaved: {N_PATH}\nSaved: {PLOTDATA_PATH}")