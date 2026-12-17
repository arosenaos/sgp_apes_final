# Analysis code for: Moisture Pathways to Convection over Dry vs. Wet Soils in the Southern Great Plains

Analysis code and Jupyter notebooks used to produce the figures in Rosen, A., Fu, R., Kuo, Y.-H., & Zhuang, Y., "Moisture Pathways to Convection over Dry vs. Wet Soils in the Southern Great Plains," submitted to *JGR: Atmospheres*.

- **v2.0** (this version): code for the revised manuscript, in `revision2/`, plus the v1.0 scripts in `scripts/` that it still depends on (listed below).
- **v1.0**: code for the original submission (`scripts/`, `notebooks/`); see the v1.0 release of this repository for its figure mapping.

## Data

ERA5 reanalysis, accessed via the Copernicus Climate Data Store:

- Hersbach, H., et al. (2020). The ERA5 global reanalysis. *Quarterly Journal of the Royal Meteorological Society*, 146(730), 1999-2049.
- ERA5 hourly data on pressure levels from 1940 to present. https://doi.org/10.24381/cds.bd0915c6
- ERA5 hourly data on single levels from 1940 to present. https://doi.org/10.24381/cds.adbb2d47

ARM Southern Great Plains observations, available through the ARM Data Discovery portal (https://adc.arm.gov/discovery):

- Oklahoma Mesonet soil moisture (okmsoilX1). https://doi.org/10.5439/1432043
- Central Facility radiosondes (sondewnpn). https://doi.org/10.5439/1595321
- Arkansas-Red Basin River Forecast Center precipitation (ABRFCPRECIP). https://doi.org/10.5439/1433380

Raw data and large intermediate products (classified master dataframes, cached arrays) are not included due to size; running the scripts below regenerates them.

## Repository structure

```
revision2/scripts/     compute scripts for the revised manuscript (v2.0)
revision2/notebooks/   finalized_figures_apes_paper_post_revisions.ipynb (plotting cells for all figures)
                       apes_paper_revision2_clustering.ipynb (regional 5x5 / 70% classification)
scripts/               v1.0 scripts (several still used in v2.0; see below)
notebooks/             v1.0 notebooks
data/                  pressure.pkl -- static array of pressure levels (Pa)
```

## v2.0: shared upstream steps (run first)

1. `scripts/update_master_revised_ape_logic.py` -- SMI-based dry/wet coupling and APE classification at each grid point.
2. `scripts/era5_add_sfc_pressure_to_master_revised_smi_ape_zero_precip.py` -- adds surface pressure (terrain masking).
3. `revision2/notebooks/apes_paper_revision2_clustering.ipynb` -- applies the regional classification (at least 70% of valid points in the surrounding 5x5 neighborhood share the coupling regime) and writes the regional master used by all ERA5 figures.
4. `revision2/scripts/second_revision_build_diurnal_q_df_terrain_masked_lt800.py` -- terrain-masked diurnal specific-humidity cache (ABL p_b-800 hPa, LT 800-600 hPa).

All plotting cells are in `revision2/notebooks/finalized_figures_apes_paper_post_revisions.ipynb`.

## v2.0: main-text figures

**Figure 1 -- Observation-only analysis at the ARM SGP Central Facility**
- `revision2/scripts/second_revision_arm_vs_era5_independent_classification.py`

**Figure 2 -- Climatology of coupling regimes and APEs**
- Plotting cell only (reads the regional master).

**Figure 3 -- Diurnal integrated water vapor (column, ABL, LT)**
- `revision2/scripts/second_revision_figure1_final_smi_zero_precip_screen_terrain_masked_lt800.py`

**Figure 4 -- ABL and LT moisture budgets**
1. `revision2/scripts/second_revision_era5_calculate_horizontal_advection_convergence_single_gridpoint_1979_2025_revised_smi_ape_zero_precip.py`
2. `revision2/scripts/second_revision_era5_calculate_surface_term_single_gridpoint_1979_2025_revised_smi_ape_zero_precip.py`
3. `revision2/scripts/second_revision_figure2_bl_lt_moisture_budget_block_bootstrap_lt800.py` (MFC)
4. `revision2/scripts/second_revision_era5_time_tendency_script_fast_terrain_masked_lt800.py` and `revision2/scripts/second_revision_time_tendency_block_bootstrap_terrain_masked_lt800.py` (storage tendency)
5. `revision2/scripts/second_revision_compute_qw_vertical_flux_terrain_masked.py` (vertical fluxes)
6. `revision2/scripts/second_revision_compute_et_composites.py` (ET)
7. `revision2/scripts/second_revision_precip_block_bootstrap.py` (precipitation, reference only)

**Figure 5 -- Cloud cover, ABL_t height, and cloud-base height**
- `revision2/scripts/second_revision_compute_cloud_cover_block_bootstrap.py`
- `revision2/scripts/second_revision_compute_blh_cbh_block_bootstrap.py`

**Figure 6 -- 850 hPa wind and 500 hPa geopotential height, preferred regimes (median threshold)**
- `revision2/scripts/second_revision_wind850_0lst_percentile_thresholds.py`
- `revision2/scripts/second_revision_z500_0lst_percentile_thresholds.py`

## v2.0: supporting information figures

- **Figure S1** (SMI threshold sensitivity): `revision2/scripts/second_revision_smi_threshold_sensitivity_regional_lt800.py`
- **Figures S2-S5 and Text S1** (ERA5 vs. Oklahoma Mesonet soil moisture): `scripts/compare_era5_vwc_vs_arm_domain_wide.py`, `scripts/soil_moisture_validation_brier_roc.py`, `revision2/scripts/check_vwc_range_screen.py`
- **Figure S6** (preferred regimes, median vs. 75th percentile): same scripts as Figure 6 (both thresholds)
- **Figure S7** (time-height specific humidity): `revision2/scripts/second_revision_compute_q_profile_regional5x5_70.py`
- **Figure S8** (layer budgets with residuals): same scripts as Figure 4
- **Figure S9** (MFC advection/convergence profiles): `revision2/scripts/second_revision_advection_convergence_profiles_block_bootstrap.py`
- **Figure S10** (full-column budget closure): `scripts/figure2_full_column_mfc_block_bootstrap.py`
- **Figure S11** (850 hPa geopotential height): `revision2/scripts/second_revision_z850_0lst_percentile_thresholds.py`

## Notes

- File paths in the scripts are absolute (rooted at the original analysis environment's home directory) and need to be adjusted before running.
- Several file names reflect earlier figure numbering (e.g., `figure1_...` produces Figure 3); rely on the mapping above rather than on numbers in file names.
