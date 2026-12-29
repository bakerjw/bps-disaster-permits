# BPS Building Permits — Disaster Analysis

Analysis of building permit responses to natural disasters using place-level
data from the Census Bureau's Building Permits Survey (BPS). Uses synthetic
control methods to estimate counterfactual permit trajectories for
disaster-affected places.

## Citation

If you use this code or data, please cite:

> Jack W. Baker, Nikola Blagojevi\'{c}, Shujun Zhang (2026).
> "Single-family residential reconstruction after disasters: Building Permits
> Survey data and synthetic controls" (*in review*).

## Notebooks

Run in this order:

1. **`01_build_bps_panel.ipynb`** — Downloads and assembles the BPS
   place-level monthly panel from Census Bureau text files (Jan 2000 – Oct 2025).
   Handles five different file format eras across 25 years.
   Output: `output/bps_place_monthly_panel.csv`.

2. **`02_identify_hurricane_places.ipynb`** — Identifies hurricane-affected BPS
   places from FEMA Individual Assistance data. Filters by total IA damage,
   county registration rate, average permits, and data availability.
   Output: `output/hurricane_places.csv`.

3. **`03_prepare_disaster_data.ipynb`** — Organizes data for disaster analysis.
   Builds an analysis panel for disaster-affected places, pulls FEMA Individual
   Assistance data from the OpenFEMA API, and constructs event dictionaries for
   each disaster category. Reads place selections from `output/hurricane_places.csv`
   and `config/nonhurr_place_selections.csv`.
   Output: `output/permits_panel.csv`, `output/disaster_config.json`.

4. **`04_explore_raw_permits.ipynb`** — Raw (unprocessed) time series plots for
   all disaster-affected places. Includes small multiples and per-group plots
   (Wildfires, Hurricanes, Tornadoes, Earthquakes) with survey gap shading
   and disaster date markers.

5. **`05_synthetic_control.ipynb`** — Synthetic control analysis:
   constructs counterfactual permit trajectories from weighted combinations
   of BPS donor places in the same Census region (excluding the treated
   place's own state) using NNLS on 12-month moving averages.
   Produces disaster event plots (actual vs synthetic with IA annotations),
   a stacked event study with median response curves, RMSPE ratio placebo
   tests, and selected example figures for the paper body. Places in
   `config/place_exclusions.csv` are either fully excluded or have specific
   events excluded (e.g., a second hurricane in the study period).
   SCM fits and placebo fits are cached in `output/scm_fits.pkl` and
   `output/placebo_fits.pkl`; delete these files to force re-fitting.
   Outputs: `output/scm_diagnostics.csv`, `output/rmspe_ratios.csv`.

6. **`06_compare_excess_vs_damage.ipynb`** — Compares estimated excess building
   permits (actual minus synthetic control) with building damage estimates from
   the literature. Merges SCM diagnostics with
   `config/building_damage_literature.csv`.
   Outputs: `output/damage_vs_excess_permits.csv`,
   `output/table_excess_permits.tex` (supplemental table for the paper).

### Auxiliary notebooks

- **`download_damage_data.ipynb`** — Downloads building damage assessment data
  from the FEMA ArcGIS Hub and CAL FIRE. Outputs to `damage_data/` (gitignored).
  Not required by the main pipeline.

- **`analyze_damage_data.ipynb`** — Visualizes damage state distributions
  (Affected / Minor / Major / Destroyed) for selected wildfire, tornado, and
  hurricane events using FEMA and CAL FIRE assessment data from `damage_data/`.
  Output: `figures/selected_events_damage_distribution.png`.
  Not required by the main pipeline.

### Standalone scripts

- **`analyze_donor_weights.py`** — Donor weight analysis: distribution,
  concentration, and geographic patterns. Produces `figures/fig_donor_state_heatmap.pdf`.

## Folder Layout

```
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── paper.mplstyle                              # Matplotlib style
│
├── 01_build_bps_panel.ipynb                    # (1) Download + assemble BPS place data
├── 02_identify_hurricane_places.ipynb          # (2) Identify hurricane places from FEMA IA
├── 03_prepare_disaster_data.ipynb              # (3) Data organization + FEMA API pulls
├── 04_explore_raw_permits.ipynb                # (4) Raw data plots
├── 05_synthetic_control.ipynb                  # (5) Synthetic control analysis
├── 06_compare_excess_vs_damage.ipynb           # (6) Excess permits vs building damage
├── download_damage_data.ipynb                  # Auxiliary: download FEMA/CAL FIRE damage data
├── analyze_damage_data.ipynb                   # Auxiliary: visualize FEMA/CAL FIRE damage distributions
├── analyze_donor_weights.py                    # Donor weight analysis (standalone script)
│
├── config/                                     # Analysis inputs (version-controlled)
│   ├── nonhurr_place_selections.csv            # Fire, tornado, earthquake place selections (manual)
│   ├── place_exclusions.csv                    # Per-place/event exclusion flags and notes (manual)
│   ├── building_damage_literature.csv          # Damage counts from literature (manual)
│   ├── fema_disasters_by_metro.csv             # FEMA disaster declarations by metro
│   └── bps_metro_monthly_panel.csv             # Metro-level panel for CBSA mapping
│
├── output/                                     # Generated data (gitignored, re-created by notebooks)
│   ├── bps_place_monthly_panel.csv             # Full BPS place panel (~312 MB)
│   ├── permits_panel.csv                       # Analysis panel for disaster-affected places
│   ├── hurricane_places.csv                    # Hurricane place selections (auto-generated)
│   ├── disaster_config.json                    # Event dicts, gap info, IA summary
│   ├── scm_diagnostics.csv                     # SCM fit quality and excess permits
│   ├── scm_fits.pkl                            # Cached SCM fits (delete to re-fit)
│   ├── placebo_fits.pkl                        # Cached placebo fits (delete to re-fit)
│   ├── rmspe_ratios.csv                        # Post/pre RMSPE ratios for all places
│   ├── damage_vs_excess_permits.csv            # Merged damage vs excess permits table
│   └── table_excess_permits.tex                # LaTeX table (paper supplemental info)
│
├── figures/                                    # PDF figures (gitignored, re-created by notebooks)
└── raw_data/                                   # Downloaded BPS text files (gitignored)
```

## Data Notes

- **BPS survey regime changes**: ~2,600 places dropped in the 2015 redesign;
  ~11,500 places added in the 2022 expansion. This creates gaps (2015–2021)
  for some disaster-affected places. Missing months = absent from survey
  (distinct from zero permits).
- **Four disaster categories**: Wildfires, Hurricanes, Tornadoes, Earthquakes.
  Hurricane places are identified systematically via FEMA IA data; other
  categories are selected manually in `config/nonhurr_place_selections.csv`.
  "County" entries refer to unincorporated areas of that county.
- **Place exclusions**: `config/place_exclusions.csv` supports two modes: full
  exclusion (place dropped entirely, e.g., data gaps or reporting
  inconsistencies) and event-specific exclusion (only the named event is
  dropped, e.g., a second hurricane). 19 hurricane places have a second
  hurricane excluded but keep their first; 6 places are fully excluded
  (4 with BPS data gaps, 1 with survey gap, 1 with reporting inconsistencies).
  Excluded places are still plotted for visual inspection.
- **Event window**: Only disasters from 2005–2023 are analyzed. Events from
  2024 onward are excluded due to insufficient post-disaster data.
- **Synthetic control**: For each disaster place, a counterfactual is
  constructed from BPS donor places using non-negative least squares
  (NNLS) on 12-month moving averages. Donors come from other states in the
  treated place's Census region, exclude disaster-affected places, and
  average >=2 permits/month before the disaster. The 200 donors most
  correlated with the treated place are candidates for the fit; most
  receive zero weight (median of 13 with nonzero weight). No sum-to-1
  constraint (relaxed NNLS outperforms classic SCM when treated and donors
  differ in scale).
- **Caching**: SCM fits are cached as pickle files in `output/`. Delete
  `scm_fits.pkl` or `placebo_fits.pkl` to force re-fitting after changing
  inputs or code.

## Reproducibility

Running the full pipeline from scratch requires:
- **Disk space**: ~500 MB for downloaded BPS text files (`raw_data/`) plus
  ~350 MB for generated outputs (`output/`). ~700MB for downloaded damage data (`damage_data/`)
- **Network access**: Notebook 1 downloads ~1,240 files from the Census Bureau;
  notebook 3 queries the OpenFEMA API. Both can take 10–30 minutes depending
  on server speed. The auxiliary `download_damage_data.ipynb` fetches assessment
  data from the FEMA ArcGIS Hub and CAL FIRE; run it before `analyze_damage_data.ipynb`.
- **Runtime**: Notebook 5 (synthetic control fitting + placebo tests) is the
  most compute-intensive step (~5–10 minutes). All other notebooks run in
  under a minute.

## Environment

Python 3.12+ with dependencies listed in `requirements.txt`:

```bash
pip install -r requirements.txt
```

The core pipeline (notebooks 01–06) requires pandas, numpy, matplotlib, scipy,
and requests. The two auxiliary notebooks (`download_damage_data.ipynb` and
`analyze_damage_data.ipynb`) additionally require geopandas.

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
