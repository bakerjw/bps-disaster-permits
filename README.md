# BPS Building Permits — Disaster Analysis

Analysis of building permit responses to natural disasters using place-level
data from the Census Bureau's Building Permits Survey (BPS). Uses synthetic
control methods to estimate counterfactual permit trajectories for
disaster-affected places.

## Notebooks

Run in this order:

1. **`build_permit_place_monthly.ipynb`** — Downloads and assembles the BPS
   place-level monthly panel from Census Bureau text files (Jan 2000 – Oct 2025).
   Handles five different file format eras across 25 years.
   Output: `output/bps_place_monthly_panel.csv`.

2. **`identify_hurricane_places.ipynb`** — Identifies hurricane-affected BPS
   places from FEMA Individual Assistance data. Filters by total IA damage,
   county registration rate, average permits, and data availability.
   Output: `output/hurricane_places.csv`.

3. **`prepare_disaster_data.ipynb`** — Organizes data for disaster analysis.
   Builds an analysis panel for disaster-affected places, pulls FEMA Individual
   Assistance data from the OpenFEMA API, and constructs event dictionaries for
   each disaster category. Reads place selections from `output/hurricane_places.csv`
   and `config/nonhurr_place_selections.csv`.
   Output: `output/permits_panel.csv`, `output/disaster_config.json`.

4. **`explore_raw_permits.ipynb`** — Raw (unprocessed) time series plots for
   all disaster-affected places. Includes small multiples and per-group plots
   (Wildfires, Hurricanes, Tornadoes, Earthquakes) with survey gap shading
   and disaster date markers.

5. **`analyze_disaster_permits.ipynb`** — Synthetic control analysis:
   constructs counterfactual permit trajectories from weighted combinations
   of same-state BPS donor places using NNLS on 12-month moving averages.
   Produces disaster event plots (actual vs synthetic with IA annotations),
   a stacked event study with median response curves, RMSPE ratio placebo
   tests, and selected example figures for the paper body. Places in
   `config/place_exclusions.csv` are either fully excluded or have specific
   events excluded (e.g., a second hurricane in the study period).
   SCM fits and placebo fits are cached in `output/scm_fits.pkl` and
   `output/placebo_fits.pkl`; delete these files to force re-fitting.
   Outputs: `output/scm_diagnostics.csv`, `output/rmspe_ratios.csv`.

6. **`analyze_excess.ipynb`** — Compares estimated excess building permits
   (actual minus synthetic control) with building damage estimates from the
   literature. Merges SCM diagnostics with `config/Building damage literature review.csv`.
   Output: `output/damage_vs_excess_permits.csv`.

### Standalone scripts

- **`analyze_donor_weights.py`** — Donor weight analysis: distribution,
  concentration, and geographic patterns. Produces `figures/fig_donor_state_heatmap.pdf`.

## Folder Layout

```
BPS permits/
├── README.md
├── .gitignore
├── paper.mplstyle                    # Matplotlib style (Source Sans Pro, custom colors)
│
├── build_permit_place_monthly.ipynb  # (1) Download + assemble BPS place data
├── identify_hurricane_places.ipynb   # (2) Identify hurricane places from FEMA IA
├── prepare_disaster_data.ipynb       # (3) Data organization + FEMA API pulls
├── explore_raw_permits.ipynb         # (4) Raw data plots
├── analyze_disaster_permits.ipynb    # (5) Synthetic control analysis
├── analyze_excess.ipynb              # (6) Excess permits vs building damage
├── analyze_donor_weights.py          # Donor weight analysis (standalone script)
│
├── config/                           # Analysis inputs (version-controlled)
│   ├── nonhurr_place_selections.csv  # Fire, tornado, earthquake place selections (manual)
│   ├── place_exclusions.csv          # Per-place/event exclusion flags and notes (manual)
│   ├── Building damage literature review.csv  # Damage counts from literature (manual)
│   ├── fema_disasters_by_metro.csv   # FEMA disaster declarations by metro (from old pipeline)
│   └── bps_metro_monthly_panel.csv   # Metro-level panel for CBSA mapping (from old pipeline)
│
├── output/                           # Generated data (gitignored, re-created by notebooks)
│   ├── bps_place_monthly_panel.csv   # Full BPS place panel (312 MB)
│   ├── permits_panel.csv             # Analysis panel for disaster-affected places
│   ├── hurricane_places.csv          # Hurricane place selections (auto-generated)
│   ├── disaster_config.json          # Event dicts, gap info, IA summary
│   ├── scm_diagnostics.csv           # SCM fit quality and excess permits
│   ├── scm_fits.pkl                  # Cached SCM fits (delete to re-fit)
│   ├── placebo_fits.pkl              # Cached placebo fits (delete to re-fit)
│   ├── rmspe_ratios.csv              # Post/pre RMSPE ratios for all places
│   └── damage_vs_excess_permits.csv  # Merged damage vs excess permits table
│
├── figures/                          # PDF figures (gitignored, re-created by notebooks)
├── raw_data/                         # Downloaded BPS text files (gitignored)
│
└── old/                              # Archived metro-level analysis (gitignored)
    └── (legacy notebooks and data from metro-level analysis)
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
  constructed from same-state BPS donor places using non-negative least
  squares (NNLS) on 12-month moving averages. Donor pool: top 50 most
  correlated same-state places with >=2 permits/month. No sum-to-1
  constraint (relaxed NNLS outperforms classic SCM when treated and donors
  differ in scale).
- **Caching**: SCM fits are cached as pickle files in `output/`. Delete
  `scm_fits.pkl` or `placebo_fits.pkl` to force re-fitting after changing
  inputs or code.

## Environment

- Python 3.12 (conda `data_analysis` environment)
- Key packages: pandas, numpy, matplotlib, scipy, statsmodels, requests
