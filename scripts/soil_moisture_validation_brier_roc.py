import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ======================================================================
# ROC curve for the ERA5-vs-ARM SMI-equivalent dry/wet classification
# (extends the existing TERTIARY classification check in
# compare_era5_vwc_vs_arm_domain_wide.py, which only reports a 3x3
# confusion matrix + exact-agreement % at a single fixed threshold).
#
# The confusion matrix treats ERA5's classification as a fixed hard call
# (dry/moderate/wet at the SAME 0.30/0.70 thresholds as ARM). ROC/AUC
# instead asks: across ALL possible decision thresholds on ERA5's
# continuous SMI value, how well does it separate ARM's own dry-vs-not
# (and wet-vs-not) observed states? This is threshold-independent and
# is the more standard way to report detection skill for a continuous
# proxy variable.
#
# GROUND TRUTH: ARM's own SMI-equivalent (smi_arm, built from ARM VWC +
# each station's local theta_pwp/theta_cap -- identical formula/thresholds
# to compare_era5_vwc_vs_arm_domain_wide.py's STEP 7) classified at the
# SAME 0.30/0.70 thresholds used everywhere else in this project.
# PREDICTOR: ERA5's continuous smi_era5 value (not thresholded) --
#   dry-detection score  = 1 - smi_era5  (higher = more likely dry)
#   wet-detection score  = smi_era5      (higher = more likely wet)
# (No Brier score here -- treating the raw SMI value as a calibrated
# probability turned out to be a separate, murkier question tied to
# ERA5's known wet bias rather than a clean discrimination measure; AUC
# alone is the threshold-independent discrimination result worth
# reporting.)
#
# NO RAW ARM/ERA5 DATA RELOADED -- reuses the already-saved
# era5_vwc_vs_arm_domain_wide_plotdata.pkl's `merged_long` (raw VWC +
# per-station theta_pwp/theta_cap, already merged), and simply
# recomputes smi_arm/smi_era5 from it directly, same as STEP 7 of
# compare_era5_vwc_vs_arm_domain_wide.py, without repeating either of
# that script's two slow multi-year extraction steps.
# ======================================================================

HOME = os.path.expanduser("~")
PLOTDATA_PATH = os.path.join(HOME, "sensitivity_analyses", "independent_soil_moisture_validation_domain_wide",
                              "era5_vwc_vs_arm_domain_wide_plotdata.pkl")
OUT_DIR = os.path.join(HOME, "sensitivity_analyses", "independent_soil_moisture_validation_domain_wide")

SMI_DRY_THRESH, SMI_WET_THRESH = 0.30, 0.70  # matches compare_era5_vwc_vs_arm_domain_wide.py


def roc_curve_manual(scores, labels):
    """Manual ROC curve (no sklearn dependency): sweep every distinct score
    value as a decision threshold (predict positive if score >= threshold),
    compute TPR/FPR at each. labels must be 0/1 ints, scores higher = more
    positive."""
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=int)
    n_pos = int(labels.sum())
    n_neg = int((1 - labels).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError(f"Need at least one positive and one negative label (n_pos={n_pos}, n_neg={n_neg}).")

    order = np.argsort(-scores)  # descending
    scores_sorted = scores[order]
    labels_sorted = labels[order]

    tp_cum = np.cumsum(labels_sorted)
    fp_cum = np.cumsum(1 - labels_sorted)

    # collapse to one point per distinct threshold (ties get the same point)
    distinct_idx = np.where(np.diff(scores_sorted) != 0)[0]
    distinct_idx = np.concatenate([distinct_idx, [len(scores_sorted) - 1]])

    tpr = tp_cum[distinct_idx] / n_pos
    fpr = fp_cum[distinct_idx] / n_neg
    tpr = np.concatenate([[0.0], tpr, [1.0]])
    fpr = np.concatenate([[0.0], fpr, [1.0]])
    return fpr, tpr


def auc_trapezoidal(fpr, tpr):
    order = np.argsort(fpr)
    return float(np.trapz(tpr[order], fpr[order]))


# ======================================================================
# STEP 1: load + recompute smi_arm/smi_era5 from the existing bundle
# ======================================================================
print(f"Loading {PLOTDATA_PATH} ...")
if not os.path.exists(PLOTDATA_PATH):
    raise FileNotFoundError(
        f"{PLOTDATA_PATH} not found -- run compare_era5_vwc_vs_arm_domain_wide.py first."
    )
with open(PLOTDATA_PATH, "rb") as f:
    bundle = pickle.load(f)

merged_long = bundle["merged_long"]
required_cols = ["vwc_combined", "vwc_combined_era5", "theta_pwp", "theta_cap"]
missing = [c for c in required_cols if c not in merged_long.columns]
if missing:
    raise ValueError(f"merged_long is missing required columns: {missing}")

valid_theta = merged_long["theta_pwp"].notna() & merged_long["theta_cap"].notna()
n_dropped = int((~valid_theta).sum())
if n_dropped > 0:
    print(f"  dropping {n_dropped:,} rows with no theta_pwp/theta_cap lookup for their soil type "
          f"(matches compare_era5_vwc_vs_arm_domain_wide.py's own STEP 7 filter)")
class_df = merged_long[valid_theta].copy()
class_df["smi_arm"] = (class_df["vwc_combined"] - class_df["theta_pwp"]) / (class_df["theta_cap"] - class_df["theta_pwp"])
class_df["smi_era5"] = (class_df["vwc_combined_era5"] - class_df["theta_pwp"]) / (class_df["theta_cap"] - class_df["theta_pwp"])
print(f"  {len(class_df):,} station-days with valid smi_arm/smi_era5")

class_df["y_dry"] = (class_df["smi_arm"] <= SMI_DRY_THRESH).astype(int)
class_df["y_wet"] = (class_df["smi_arm"] >= SMI_WET_THRESH).astype(int)
n_dry, n_wet = int(class_df["y_dry"].sum()), int(class_df["y_wet"].sum())
print(f"  ARM-observed base rates: dry={n_dry:,} ({100*n_dry/len(class_df):.1f}%), "
      f"wet={n_wet:,} ({100*n_wet/len(class_df):.1f}%), n_total={len(class_df):,}")

class_df["dry_score"] = 1.0 - class_df["smi_era5"]
class_df["wet_score"] = class_df["smi_era5"]

# ======================================================================
# STEP 2: ROC, dry-detection and wet-detection
# ======================================================================
print("\n" + "=" * 70)
print("STEP 2: ROC curves")
print("=" * 70)

results = {}
for name, score_col, label_col in [("dry", "dry_score", "y_dry"), ("wet", "wet_score", "y_wet")]:
    fpr, tpr = roc_curve_manual(class_df[score_col].values, class_df[label_col].values)
    auc = auc_trapezoidal(fpr, tpr)
    results[name] = {"fpr": fpr, "tpr": tpr, "auc": auc,
                      "n": len(class_df), "n_positive": int(class_df[label_col].sum())}
    print(f"\n{name.upper()}-detection (ARM-observed {name}, ERA5 continuous SMI as score):")
    print(f"  AUC = {auc:.3f}  (0.5 = no skill, 1.0 = perfect separation)")

# ======================================================================
# STEP 3: plot ROC curves side by side
# ======================================================================
fig, axes = plt.subplots(1, 2, figsize=(11, 5))
for ax, name in zip(axes, ["dry", "wet"]):
    r = results[name]
    ax.plot(r["fpr"], r["tpr"], color="#1F4E79", lw=2, label=f"AUC = {r['auc']:.3f}")
    ax.plot([0, 1], [0, 1], color="grey", lw=1, linestyle="--", label="no skill (AUC=0.5)")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(f"{name.capitalize()}-detection ROC\n"
                 f"(ARM-observed {name}, n={r['n_positive']:,}/{r['n']:,})", fontsize=10)
    ax.legend(loc="lower right", fontsize=9)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")

fig.suptitle("ERA5 continuous SMI vs. ARM-observed dry/wet state (domain-wide, all stations)", fontsize=12)
fig.tight_layout()
fig_path = os.path.join(OUT_DIR, "soil_moisture_validation_roc.png")
fig.savefig(fig_path, dpi=250, bbox_inches="tight")
print(f"\nSaved ROC figure to {fig_path}")

# ======================================================================
# STEP 4: save results bundle
# ======================================================================
out_path = os.path.join(OUT_DIR, "soil_moisture_validation_roc_results.pkl")
with open(out_path, "wb") as f:
    pickle.dump({"results": results, "smi_dry_thresh": SMI_DRY_THRESH, "smi_wet_thresh": SMI_WET_THRESH,
                 "n_dropped_no_theta": n_dropped}, f)
print(f"Saved results bundle to {out_path}")

print("\nDone. AUC > 0.5 confirms ERA5's continuous SMI has real discriminating skill for ARM's "
      "observed dry/wet state, independent of the specific 0.30/0.70 threshold choice used elsewhere "
      "in this project (which only affects the ground-truth label here, not the ROC sweep itself).")