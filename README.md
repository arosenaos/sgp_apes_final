# Analysis code for: Moisture Pathways to Convection over Dry vs. Wet Soils in the Southern Great Plains

Analysis code and Jupyter notebooks used to produce the figures in Rosen, A., Fu, R., Kuo, Y.-H., & Zhuang, Y., "Moisture Pathways to Convection over Dry vs. Wet Soils in the Southern Great Plains," submitted to *JGR: Atmospheres*.

## Data

Raw input data are ERA5 reanalysis, accessed via the Copernicus Climate Data Store:

- Hersbach, H., Bell, B., Berrisford, P., et al. (2020). The ERA5 global reanalysis. *Quarterly Journal of the Royal Meteorological Society*, 146(730), 1999-2049.
- ERA5 hourly data on pressure levels from 1940 to present [Dataset]. Copernicus Climate Change Service (C3S) Climate Data Store (CDS). https://doi.org/10.24381/cds.bd0915c6
- ERA5 hourly data on single levels from 1940 to present [Dataset]. Copernicus Climate Change Service (C3S) Climate Data Store (CDS). https://doi.org/10.24381/cds.adbb2d47

Raw ERA5 files and large intermediate data products (the classified master dataframe, per-hour cached arrays, per-event profile pickles) are not included in this archive due to size. Running the scripts below in order regenerates all of them from the raw ERA5 data.

## Repository structure

```
scripts/      all analysis/compute scripts (Python), listed below by figure
notebooks/    Jupyter notebooks containing the plotting cells for every figure
data/         pressure.pkl -- static array of pressure levels (Pa) used in Figure 6
```

## Note on figure numbering

Several script and cached-file names reflect an earlier draft's figure numbering, which does not match the published manuscript's figure numbers (the correspondence changed during revision, including a consolidation of two original figures into the current Figure 7). The table below maps every script explicitly to its actual manuscript figure number -- rely on this table, not on figure numbers embedded in filenames.

## Shared upstream scripts (run first)

These build the classified master dataframe and cached moisture fields used by multiple figures below.

1. `update_master_revised_ape_logic.py` -- builds the revised SMI-based dry/wet APE classification.
2. `build_diurnal_q_df_terrain_masked.py` -- builds the terrain-masked diurnal specific-humidity cache.
3. `era5_add_sfc_pressure_to_master_revised_smi_ape_zero_precip.py` -- adds surface pressure to the master (needed for terrain masking in Figures 3-7 and the supplement).

## Figure 1 -- Southern Great Plains study domain map

Self-contained; no upstream dependencies. See the first cell of `notebooks/finalized_figures_apes_paper_post_revisions.ipynb`.

## Figure 2 -- Diurnal water vapor (TCWV/ABL/LT), APEs vs. coupling controls

1. `figure1_final_smi_zero_precip_screen_terrain_masked.py`

Plotting cell: `notebooks/finalized_figures_apes_paper_post_revisions.ipynb`, Figure 2 section.

## Figure 3 -- Full moisture budget (ABL and LT layers)

Five separate components, each block-bootstrapped independently:

1. `era5_calculate_horizontal_advection_convergence_single_gridpoint_1979_2025_revised_smi_ape_zero_precip.py` (MFC, part 1)
2. `era5_calculate_surface_term_single_gridpoint_1979_2025_revised_smi_ape_zero_precip.py` (MFC, part 2)
3. `figure2_bl_lt_moisture_budget_block_bootstrap.py` (MFC combiner)
4. `time_tendency_block_bootstrap_terrain_masked.py` (dq/dt)
5. `compute_qw_vertical_flux_terrain_masked.py` (vertical flux terms)
6. `precip_block_bootstrap.py` (-P)
7. `compute_et_composites.py` (ET; run with `MODE="production"`)

Plotting cell: `notebooks/finalized_figures_apes_paper_post_revisions.ipynb`, Figure 3 section.

## Figure 4 -- Cloud cover (LCC/MCC/HCC) diurnal composite

1. `compute_cloud_cover_block_bootstrap.py`

Plotting cell: `notebooks/finalized_figures_apes_paper_post_revisions.ipynb`, Figure 4 section.

## Figure 5 -- ABLt height / cloud base height diurnal composite

1. `compute_blh_cbh_block_bootstrap.py`

Plotting cell: `notebooks/finalized_figures_apes_paper_post_revisions.ipynb`, Figure 5 section.

## Figure 6 -- Horizontal moisture advection and convergence vertical profiles

1. `era5_calculate_horizontal_advection_convergence_single_gridpoint_1979_2025_revised_smi_ape_zero_precip.py` (shared with Figure 3)
2. `advection_convergence_profiles_block_bootstrap.py`

Plotting cell: `notebooks/finalized_figures_apes_paper_post_revisions.ipynb`, Figure 6 section.

## Figure 7 -- 850 hPa wind and 500 hPa geopotential height composites

1. `plot_850hpa_winds_new_master_all_hours_terrain_masked.py`
2. `compute_z500_composite_new_master_all_hours.py`

Combined plotting cell: `notebooks/finalized_figures_apes_paper_post_revisions.ipynb`, Figure 7 section.

## Supplementary figures

**Figure S10 (time-height cross section of specific humidity):**
1. `compute_q_profile_and_raw_wind_convergence.py` -- requires the hourly cached arrays built by the Figure 3/6 advection-convergence script run with `USE_CACHE=True`.

Plotting cell: `notebooks/finalized_figures_apes_paper_post_revisions.ipynb`, supplementary section.

**Figure S11 (850 hPa geopotential height composite):**
1. `compute_z850_composite_new_master.py`

Plotting cell: `notebooks/finalized_figures_apes_paper_post_revisions.ipynb`, supplementary section.

**Figure S12 (full-column moisture budget residual check):**
1. `figure2_full_column_mfc_block_bootstrap.py` (full-column MFC; reuses cached output from the Figure 3/6 advection-convergence and surface-term scripts)
2. Reuses `time_tendency_block_bootstrap_terrain_masked.py`, `precip_block_bootstrap.py`, and `compute_et_composites.py` output from Figure 3.

Plotting cell: `notebooks/finalized_figures_apes_paper_post_revisions.ipynb`, supplementary section.

**Regime grid-point-threshold sensitivity (850 hPa wind and 500 hPa geopotential height):**
1. `regime_threshold_sensitivity_wind850.py`
2. `regime_threshold_sensitivity_z500.py`

Plotting cells: `notebooks/finalized_figures_apes_paper_post_revisions.ipynb`, supplementary section.

**Independent soil moisture validation (domain-wide, ERA5 vs. ARM/Oklahoma Mesonet):**
1. `compare_era5_vwc_vs_arm_domain_wide.py`
2. `soil_moisture_validation_brier_roc.py`

Plotting cells: `notebooks/arm_era_soil_moisture_comparison.ipynb`.

## Notes

- An additional APE classification criterion (requiring outgoing longwave radiation evidence of deep convection) was explored during revision but not adopted in the final analysis; code implementing that variant is not included here.
- File paths within these scripts are absolute (rooted at the original analysis environment's home directory) and will need to be adjusted to your own environment before running.
