"""
Analyze synthetic control donor weights: distribution, concentration,
and geographic patterns.

Replicates the SCM fitting from analyze_disaster_permits.ipynb (cell 3-4)
and then performs detailed donor weight analysis.

Outputs figures to figures/ directory.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import json
import re
from pathlib import Path
from scipy.optimize import nnls
from collections import Counter, defaultdict

# ── Paths ──
PROJECT_DIR = Path('/Users/jackbaker/Dropbox (Personal)/1 Research/5 Projects/BPS permits')
OUTPUT_DIR  = PROJECT_DIR / 'output'
CONFIG_DIR  = PROJECT_DIR / 'config'
OLD_DIR     = PROJECT_DIR / 'old'
FIGURES_DIR = PROJECT_DIR / 'figures'
FIGURES_DIR.mkdir(exist_ok=True)

plt.style.use(str(PROJECT_DIR / 'paper.mplstyle'))

# ── State / Region mappings ──
STATE_FIPS = {
    '01':'AL','02':'AK','04':'AZ','05':'AR','06':'CA','08':'CO','09':'CT',
    '10':'DE','11':'DC','12':'FL','13':'GA','15':'HI','16':'ID','17':'IL',
    '18':'IN','19':'IA','20':'KS','21':'KY','22':'LA','23':'ME','24':'MD',
    '25':'MA','26':'MI','27':'MN','28':'MS','29':'MO','30':'MT','31':'NE',
    '32':'NV','33':'NH','34':'NJ','35':'NM','36':'NY','37':'NC','38':'ND',
    '39':'OH','40':'OK','41':'OR','42':'PA','44':'RI','45':'SC','46':'SD',
    '47':'TN','48':'TX','49':'UT','50':'VT','51':'VA','53':'WA','54':'WV',
    '55':'WI','56':'WY','72':'PR','78':'VI',
}

CENSUS_REGIONS = {
    'Northeast': ['09','23','25','33','34','36','42','44','50'],
    'Midwest':   ['17','18','19','20','26','27','29','31','38','39','46','55'],
    'South':     ['01','05','10','11','12','13','21','22','24','28','37','40','45','47','48','51','54'],
    'West':      ['02','04','06','08','15','16','30','32','35','41','49','53','56'],
}
STATE_TO_REGION = {}
for region, fips_list in CENSUS_REGIONS.items():
    for fips in fips_list:
        STATE_TO_REGION[fips] = region

FIPS_TO_ABBR = STATE_FIPS

def make_pseudo_name(bps_name, state_abbr):
    name = bps_name.strip()
    name = re.sub(r'\s+County\s+Unincorporated\s+Area$', ' Co. (unincorp.)', name)
    name = re.sub(r'(\s+Parish)\s+Unincorporated\s+Area$', r'\1 (unincorp.)', name)
    name = re.sub(r'\s+County$', ' Co.', name)
    name = re.sub(r'\s+township$', ' twp.', name)
    name = re.sub(r'\s+city$', ' (city)', name)
    name = re.sub(r'^San Buenaventura$', 'Ventura', name)
    name = re.sub(r'\s+town$', '', name)
    return f"{name}, {state_abbr}"

def display_label(name):
    return (name
            .replace(' Co. (unincorp.)', ' County')
            .replace(' (unincorp.)', '')
            .replace(' (city)', ''))


# =====================================================================
# 1. Load data (replicate notebook cells 1-3)
# =====================================================================
print("Loading data...")

panel = pd.read_csv(OUTPUT_DIR / 'permits_panel.csv')
panel['date'] = pd.to_datetime(
    panel['year'].astype(str) + '-' + panel['month'].astype(str) + '-01')
panel = panel.sort_values(['metro_canonical', 'date']).reset_index(drop=True)

hurr_csv = pd.read_csv(OUTPUT_DIR / 'hurricane_places.csv', dtype={'place_id': str})
nonhurr_csv = pd.read_csv(CONFIG_DIR / 'nonhurr_place_selections.csv', dtype={'place_id': str})
hurr_csv['place_id'] = hurr_csv['place_id'].str.zfill(8)
nonhurr_csv['place_id'] = nonhurr_csv['place_id'].str.zfill(8)

PLACE_PSEUDOS = {}
for _, r in hurr_csv.drop_duplicates('place_id').iterrows():
    st = STATE_FIPS.get(r['place_id'][:2], '??')
    PLACE_PSEUDOS[r['place_id']] = make_pseudo_name(r['place_name'], st)
for _, r in nonhurr_csv.iterrows():
    PLACE_PSEUDOS[r['place_id']] = r['pseudo_name']

name_to_pid = {v: k for k, v in PLACE_PSEUDOS.items()}

# Build event dicts
hurr_events = {}
for _, r in hurr_csv.iterrows():
    pname = PLACE_PSEUDOS[r['place_id']]
    hurr_events.setdefault(pname, []).append(
        (r['hurricane_date'], r['hurricane_name'], None))
for k in hurr_events:
    seen = set()
    deduped = []
    for e in hurr_events[k]:
        key = (e[0], e[1])
        if key not in seen:
            seen.add(key)
            deduped.append(e)
    hurr_events[k] = sorted(deduped)

fire_events, tornado_events, earthquake_events = {}, {}, {}
for _, r in nonhurr_csv.iterrows():
    pname = r['pseudo_name']
    dn = int(r['dn_csv']) if pd.notna(r['dn_csv']) else None
    event = (r['date_csv'], r['disaster'], dn)
    if r['type'] == 'Fire':
        fire_events.setdefault(pname, []).append(event)
    elif r['type'] == 'Tornado':
        tornado_events.setdefault(pname, []).append(event)
    elif r['type'] == 'Earthquake':
        earthquake_events.setdefault(pname, []).append(event)
for d in [fire_events, tornado_events, earthquake_events]:
    for k in d:
        d[k].sort()

EVENT_CUTOFF = '2024-01-01'
for events_dict in [fire_events, hurr_events, tornado_events, earthquake_events]:
    for place in list(events_dict.keys()):
        events_dict[place] = [e for e in events_dict[place] if e[0] < EVENT_CUTOFF]
        if not events_dict[place]:
            del events_dict[place]

# Load exclusions
_excl_path = CONFIG_DIR / 'place_exclusions.csv'
EXCLUDED_PLACES = set()
EXCLUDED_EVENTS = {}
if _excl_path.exists():
    _excl_df = pd.read_csv(_excl_path, dtype={'place_id': str})
    _excl_df['place_id'] = _excl_df['place_id'].str.zfill(8)
    for _, _r in _excl_df[_excl_df['exclude'] == 1].iterrows():
        pname = PLACE_PSEUDOS.get(_r['place_id'])
        if not pname:
            continue
        evt_name = str(_r.get('event_name', '')) if pd.notna(_r.get('event_name')) else ''
        if evt_name and 'Previous disaster' in str(_r.get('notes', '')):
            EXCLUDED_EVENTS.setdefault(pname, []).append((str(_r.get('event_date', '')), evt_name))
        else:
            EXCLUDED_PLACES.add(pname)

for d in [fire_events, hurr_events, tornado_events, earthquake_events]:
    for excl in EXCLUDED_PLACES:
        d.pop(excl, None)
for pname, excl_list in EXCLUDED_EVENTS.items():
    if pname in hurr_events:
        excl_names = {e[1] for e in excl_list}
        hurr_events[pname] = [e for e in hurr_events[pname] if e[1] not in excl_names]
        if not hurr_events[pname]:
            del hurr_events[pname]

all_events = {}
for d in [fire_events, hurr_events, tornado_events, earthquake_events]:
    for k, v in d.items():
        all_events.setdefault(k, []).extend(v)

# Classify each place by disaster type
place_type = {}
for p in fire_events:
    place_type[p] = 'Wildfire'
for p in hurr_events:
    place_type[p] = 'Hurricane'
for p in tornado_events:
    place_type[p] = 'Tornado'
for p in earthquake_events:
    place_type[p] = 'Earthquake'

print(f"Events: {len(fire_events)} fire, {len(hurr_events)} hurricane, "
      f"{len(tornado_events)} tornado, {len(earthquake_events)} earthquake")
print(f"Total treated: {len(all_events)} places")

# ── Load donor pool ──
RELEVANT_STATES = set(pid[:2] for pid in PLACE_PSEUDOS.keys())
REGIONAL_STATES = set()
for pid in PLACE_PSEUDOS.keys():
    reg = STATE_TO_REGION.get(pid[:2])
    if reg:
        for st in CENSUS_REGIONS[reg]:
            REGIONAL_STATES.add(st)

print(f"Loading BPS place panel ({len(REGIONAL_STATES)} states)...")
cols = ['place_id', 'state_code', 'year', 'month', 'units_1', 'place_name']
chunks = []
for chunk in pd.read_csv(OUTPUT_DIR / 'bps_place_monthly_panel.csv',
                         usecols=cols, chunksize=500000):
    chunk['state_fips'] = chunk['place_id'].astype(str).str.zfill(8).str[:2]
    chunk = chunk[chunk['state_fips'].isin(REGIONAL_STATES)]
    chunks.append(chunk)
donors_raw = pd.concat(chunks, ignore_index=True)
donors_raw['date'] = pd.to_datetime(
    donors_raw['year'].astype(str) + '-' + donors_raw['month'].astype(str) + '-01')
donors_raw['pid_str'] = donors_raw['place_id'].astype(str).str.zfill(8)

treated_pids = set(PLACE_PSEUDOS.keys())
donor_pool = donors_raw[~donors_raw['pid_str'].isin(treated_pids)].copy()
print(f"Donor pool: {donor_pool['pid_str'].nunique():,} places")


# =====================================================================
# 2. Fit SCM (replicate notebook cell 3-4)
# =====================================================================

def fit_synthetic_control(y_pre, X_pre):
    N = X_pre.shape[1]
    if N == 0:
        return np.array([])
    w, _ = nnls(X_pre, y_pre)
    return w


def build_scm_for_place(place_name, pre_end_date, donor_pool, panel,
                        n_top_donors=50, min_avg_permits=2.0,
                        donor_mode='same_state', treated_pid=None,
                        treated_series=None):
    if treated_pid is not None and treated_series is not None:
        pid = treated_pid
        state = pid[:2]
        actual_raw = treated_series.copy()
        all_dates = sorted(actual_raw.index)
        pre_end_ts = pd.Timestamp(pre_end_date)
        pre_dates = sorted([d for d in all_dates if pd.Timestamp(d) < pre_end_ts])
    else:
        pid = name_to_pid.get(place_name)
        if not pid:
            return None
        state = pid[:2]
        treated = panel[panel['metro_canonical'] == place_name].sort_values('date')
        if len(treated) == 0:
            return None
        all_dates = sorted(treated['date'].values)
        actual_raw = treated.set_index('date')['units_1'].reindex(all_dates)
        pre_end_ts = pd.Timestamp(pre_end_date)
        pre_dates = sorted([d for d in all_dates if pd.Timestamp(d) < pre_end_ts])

    if len(pre_dates) < 24:
        return None
    pre_date_set = set(pre_dates)

    if donor_mode == 'same_state':
        filtered_donors = donor_pool[donor_pool['state_fips'] == state]
    elif donor_mode == 'same_region':
        region = STATE_TO_REGION.get(state, '')
        region_states = set(CENSUS_REGIONS.get(region, []))
        filtered_donors = donor_pool[donor_pool['state_fips'].isin(region_states)]
    elif donor_mode == 'regional_excl_state':
        region = STATE_TO_REGION.get(state, '')
        region_states = set(CENSUS_REGIONS.get(region, [])) - {state}
        filtered_donors = donor_pool[donor_pool['state_fips'].isin(region_states)]
    else:
        filtered_donors = donor_pool[donor_pool['state_fips'] == state]

    if treated_pid is not None:
        filtered_donors = filtered_donors[filtered_donors['pid_str'] != treated_pid]

    state_donors = filtered_donors

    data_end = pd.Timestamp(max(all_dates))
    post_end = min(pre_end_ts + pd.DateOffset(months=48), data_end)
    post_months = set(pd.date_range(pre_end_ts, post_end, freq='MS'))
    required_dates = sorted(pre_date_set | post_months)
    donor_in_window = state_donors[state_donors['date'].isin(required_dates)]
    donor_coverage = donor_in_window.groupby('pid_str')['date'].nunique()
    eligible = donor_coverage[donor_coverage == len(required_dates)].index.tolist()

    if len(eligible) < 3:
        return None

    y_raw = actual_raw.reindex(pre_dates).astype(float)
    donor_pre_data = state_donors[state_donors['date'].isin(pre_date_set) & state_donors['pid_str'].isin(eligible)]
    donor_pivot_raw = donor_pre_data.pivot_table(
        index='date', columns='pid_str', values='units_1', aggfunc='sum')
    donor_pivot_raw = donor_pivot_raw.reindex(pre_dates)
    donor_pivot_raw = donor_pivot_raw.dropna(axis=1)
    variances = donor_pivot_raw.var()
    donor_pivot_raw = donor_pivot_raw.loc[:, variances > 0]
    donor_means = donor_pivot_raw.mean()
    donor_pivot_raw = donor_pivot_raw.loc[:, donor_means >= min_avg_permits]
    eligible = donor_pivot_raw.columns.tolist()

    if len(eligible) < 3:
        return None

    y_ma = y_raw.rolling(12, min_periods=12).mean()
    X_ma = donor_pivot_raw.rolling(12, min_periods=12).mean()
    valid_ma = y_ma.notna()
    y_ma_clean = y_ma[valid_ma].values
    X_ma_clean = X_ma[valid_ma].values

    if len(y_ma_clean) < 12:
        return None

    col_valid = ~np.isnan(X_ma_clean).any(axis=0)
    X_ma_clean = X_ma_clean[:, col_valid]
    eligible = [eligible[j] for j, v in enumerate(col_valid) if v]

    if len(eligible) < 3:
        return None

    if len(eligible) > n_top_donors:
        y_std = y_ma_clean.std()
        if y_std > 0:
            corrs = np.array([np.corrcoef(y_ma_clean, X_ma_clean[:, j])[0, 1]
                              for j in range(X_ma_clean.shape[1])])
            corrs = np.nan_to_num(corrs, nan=-1)
        else:
            y_mean = y_ma_clean.mean()
            corrs = -np.abs(X_ma_clean.mean(axis=0) - y_mean)
        top_idx = np.argsort(corrs)[-n_top_donors:]
        eligible = [eligible[j] for j in top_idx]
        X_ma_clean = X_ma_clean[:, top_idx]

    weights = fit_synthetic_control(y_ma_clean, X_ma_clean)

    y_hat = X_ma_clean @ weights
    ss_res = np.sum((y_ma_clean - y_hat) ** 2)
    ss_tot = np.sum((y_ma_clean - y_ma_clean.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0

    full_monthly = pd.date_range(min(all_dates), max(all_dates), freq='MS')
    full_donor = state_donors[
        state_donors['pid_str'].isin(eligible) &
        state_donors['date'].isin(full_monthly)]
    full_pivot = full_donor.pivot_table(
        index='date', columns='pid_str', values='units_1', aggfunc='sum')
    full_pivot = full_pivot.reindex(columns=eligible).reindex(full_monthly)

    total_weight = weights.sum()
    synthetic_raw = np.full(len(full_monthly), np.nan)
    for t_idx, dt in enumerate(full_monthly):
        row = full_pivot.loc[dt]
        valid = row.notna()
        if valid.sum() == 0:
            continue
        w_valid = weights[valid.values]
        w_sum = w_valid.sum()
        if w_sum > 0 and total_weight > 0:
            if w_sum / total_weight < 0.5:
                continue
            scale = total_weight / w_sum
            synthetic_raw[t_idx] = (row[valid].values * w_valid).sum() * scale

    synthetic_series = pd.Series(synthetic_raw, index=full_monthly)
    actual_ma = actual_raw.rolling(12, min_periods=12).mean()
    synthetic_ma = synthetic_series.rolling(12, min_periods=12).mean()

    donor_names_map = (donor_pool[donor_pool['pid_str'].isin(eligible)]
                       .groupby('pid_str')['place_name'].first())

    pre_act_ma = actual_ma[actual_ma.index < pre_end_date].dropna()
    pre_syn_ma = synthetic_ma.reindex(pre_act_ma.index).dropna()
    common_idx = pre_act_ma.index.intersection(pre_syn_ma.index)
    if len(common_idx) > 0:
        y_rmspe = pre_act_ma[common_idx].values
        s_rmspe = pre_syn_ma[common_idx].values
        rmspe = np.sqrt(np.mean((y_rmspe - s_rmspe) ** 2))
        mean_pre = y_rmspe.mean()
        rmspe_pct = rmspe / mean_pre * 100 if mean_pre > 0 else np.nan
    else:
        rmspe, rmspe_pct = np.nan, np.nan

    return {
        'weights': weights,
        'donor_ids': eligible,
        'donor_names': [donor_names_map.get(d, d) for d in eligible],
        'r2': r2,
        'rmspe': rmspe,
        'rmspe_pct': rmspe_pct,
        'synthetic': synthetic_series,
        'synthetic_ma': synthetic_ma,
        'actual': actual_raw,
        'actual_ma': actual_ma,
        'pre_end': pre_end_date,
        'n_donors_eligible': len(eligible),
    }


print("\nFitting synthetic controls...")
scm_results = {}
skipped = []
for place_name in sorted(all_events.keys()):
    events = all_events[place_name]
    earliest = pd.Timestamp(min(e[0] for e in events))
    result = build_scm_for_place(place_name, earliest, donor_pool, panel,
                                 donor_mode='regional_excl_state')
    if result is None:
        skipped.append(place_name)
    else:
        scm_results[place_name] = result

print(f"Fitted: {len(scm_results)} / {len(all_events)} places")
if skipped:
    print(f"Skipped: {', '.join(display_label(s) for s in skipped)}")


# =====================================================================
# 3. Donor weight analysis
# =====================================================================
print("\n" + "=" * 70)
print("DONOR WEIGHT ANALYSIS")
print("=" * 70)

# ── 3a. Weight distribution summary ──
records = []
for place_name, res in sorted(scm_results.items()):
    w = res['weights']
    w_total = w.sum()
    w_nonzero_mask = w > 1e-6
    n_nonzero = int(w_nonzero_mask.sum())
    w_norm = w / w_total if w_total > 0 else w

    # Effective number of donors (inverse HHI)
    hhi = float(np.sum(w_norm ** 2))
    eff_donors = 1.0 / hhi if hhi > 0 else 0

    # Top donor share
    top1_share = w_norm.max()
    top3_share = np.sort(w_norm)[-3:].sum() if len(w_norm) >= 3 else w_norm.sum()
    top5_share = np.sort(w_norm)[-5:].sum() if len(w_norm) >= 5 else w_norm.sum()

    # Donor state composition
    donor_states = Counter()
    for did, wt in zip(res['donor_ids'], w):
        if wt > 1e-6:
            st_fips = did[:2]
            st_abbr = FIPS_TO_ABBR.get(st_fips, st_fips)
            donor_states[st_abbr] += wt

    # Normalize state weights
    total_nz_weight = sum(donor_states.values())
    donor_state_shares = {k: v / total_nz_weight for k, v in donor_states.items()} if total_nz_weight > 0 else {}
    n_donor_states = len(donor_states)
    top_state = max(donor_state_shares, key=donor_state_shares.get) if donor_state_shares else ''
    top_state_share = donor_state_shares.get(top_state, 0)

    # Treated place state
    pid = name_to_pid.get(place_name, '')
    treated_state = FIPS_TO_ABBR.get(pid[:2], '??')
    treated_region = STATE_TO_REGION.get(pid[:2], '??')

    dtype = place_type.get(place_name, 'Unknown')

    records.append({
        'place': place_name,
        'display': display_label(place_name),
        'type': dtype,
        'treated_state': treated_state,
        'treated_region': treated_region,
        'n_eligible': res['n_donors_eligible'],
        'n_nonzero': n_nonzero,
        'eff_donors': eff_donors,
        'hhi': hhi,
        'top1_share': top1_share,
        'top3_share': top3_share,
        'top5_share': top5_share,
        'w_sum': w_total,
        'rmspe_pct': res['rmspe_pct'],
        'r2': res['r2'],
        'n_donor_states': n_donor_states,
        'top_state': top_state,
        'top_state_share': top_state_share,
        'donor_state_shares': donor_state_shares,
    })

df = pd.DataFrame(records)

print(f"\n{'='*70}")
print("Summary statistics across {len(df)} fitted places:")
print(f"{'='*70}")
for col, label in [('n_nonzero', 'Nonzero donors'),
                   ('eff_donors', 'Effective donors (1/HHI)'),
                   ('top1_share', 'Top donor share'),
                   ('top3_share', 'Top 3 share'),
                   ('top5_share', 'Top 5 share'),
                   ('n_donor_states', 'Number of donor states')]:
    vals = df[col]
    print(f"  {label:30s}: median={vals.median():.2f}, "
          f"mean={vals.mean():.2f}, range=[{vals.min():.2f}, {vals.max():.2f}]")

# By disaster type
print(f"\nBy disaster type:")
for dtype in ['Wildfire', 'Hurricane', 'Tornado', 'Earthquake']:
    sub = df[df['type'] == dtype]
    if len(sub) == 0:
        continue
    print(f"\n  {dtype} ({len(sub)} places):")
    print(f"    Nonzero donors:    median={sub['n_nonzero'].median():.0f}, "
          f"range=[{sub['n_nonzero'].min():.0f}, {sub['n_nonzero'].max():.0f}]")
    print(f"    Effective donors:  median={sub['eff_donors'].median():.1f}")
    print(f"    Top donor share:   median={sub['top1_share'].median():.1%}")
    print(f"    Top 3 share:       median={sub['top3_share'].median():.1%}")
    print(f"    Donor states:      median={sub['n_donor_states'].median():.0f}, "
          f"range=[{sub['n_donor_states'].min():.0f}, {sub['n_donor_states'].max():.0f}]")


# ── 3b. Detailed donor state breakdown ──
print(f"\n{'='*70}")
print("DONOR STATE COMPOSITION (by treated state)")
print(f"{'='*70}")

# Group by treated state
for state in sorted(df['treated_state'].unique()):
    sub = df[df['treated_state'] == state]
    print(f"\n  Treated state: {state} ({len(sub)} places, region: {sub.iloc[0]['treated_region']})")

    # Aggregate donor state shares across places in this state
    agg_shares = Counter()
    for _, row in sub.iterrows():
        for st, share in row['donor_state_shares'].items():
            agg_shares[st] += share
    # Normalize
    total = sum(agg_shares.values())
    if total > 0:
        agg_norm = {k: v / total for k, v in agg_shares.items()}
    else:
        agg_norm = {}
    for st, share in sorted(agg_norm.items(), key=lambda x: -x[1])[:8]:
        print(f"    {st}: {share:.1%}")


# ── 3c. California wildfire donor analysis ──
print(f"\n{'='*70}")
print("CALIFORNIA WILDFIRE DONOR DETAIL")
print(f"{'='*70}")

ca_fires = df[(df['treated_state'] == 'CA') & (df['type'] == 'Wildfire')]
for _, row in ca_fires.iterrows():
    print(f"\n  {row['display']}:")
    print(f"    Eligible: {row['n_eligible']}, Nonzero: {row['n_nonzero']}, "
          f"Effective: {row['eff_donors']:.1f}")
    print(f"    Top donor share: {row['top1_share']:.1%}, Top 3: {row['top3_share']:.1%}")
    print(f"    Donor states ({row['n_donor_states']}):")
    for st, share in sorted(row['donor_state_shares'].items(), key=lambda x: -x[1]):
        print(f"      {st}: {share:.1%}")

# Also show Colorado fires
co_fires = df[(df['treated_state'] == 'CO') & (df['type'] == 'Wildfire')]
if len(co_fires) > 0:
    print(f"\n  --- Colorado Wildfire Places ---")
    for _, row in co_fires.iterrows():
        print(f"\n  {row['display']}:")
        print(f"    Eligible: {row['n_eligible']}, Nonzero: {row['n_nonzero']}, "
              f"Effective: {row['eff_donors']:.1f}")
        print(f"    Donor states ({row['n_donor_states']}):")
        for st, share in sorted(row['donor_state_shares'].items(), key=lambda x: -x[1]):
            print(f"      {st}: {share:.1%}")


# =====================================================================
# 4. Figures
# =====================================================================
print(f"\n{'='*70}")
print("GENERATING FIGURES")
print(f"{'='*70}")

type_colors = {'Wildfire': '#d62728', 'Hurricane': '#1f77b4',
               'Tornado': '#2ca02c', 'Earthquake': '#ff7f0e'}
type_markers = {'Wildfire': 'o', 'Hurricane': 's',
                'Tornado': '^', 'Earthquake': 'D'}

# ── Figure 1: Distribution of nonzero donors and effective donors ──
fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))

ax = axes[0]
for dtype in ['Wildfire', 'Hurricane', 'Tornado', 'Earthquake']:
    sub = df[df['type'] == dtype]
    if len(sub) == 0:
        continue
    ax.scatter(sub.index, sub['n_nonzero'], label=dtype, s=25, alpha=0.8,
               color=type_colors[dtype], marker=type_markers[dtype], edgecolors='k', linewidth=0.3)
ax.axhline(df['n_nonzero'].median(), color='gray', linestyle='--', linewidth=1,
           label=f'Median = {df["n_nonzero"].median():.1f}')
ax.set_ylabel('Number of nonzero donors')
ax.set_xlabel('Place (sorted)')
ax.set_title('(a) Nonzero donors per place')
ax.legend(fontsize=7, loc='upper left')
ax.grid(True, alpha=0.2)

ax = axes[1]
for dtype in ['Wildfire', 'Hurricane', 'Tornado', 'Earthquake']:
    sub = df[df['type'] == dtype]
    if len(sub) == 0:
        continue
    ax.scatter(sub.index, sub['eff_donors'], label=dtype, s=25, alpha=0.8,
               color=type_colors[dtype], marker=type_markers[dtype], edgecolors='k', linewidth=0.3)
ax.axhline(df['eff_donors'].median(), color='gray', linestyle='--', linewidth=1,
           label=f'Median = {df["eff_donors"].median():.1f}')
ax.set_ylabel('Effective donors (1/HHI)')
ax.set_xlabel('Place (sorted)')
ax.set_title('(b) Effective donors per place')
ax.legend(fontsize=7, loc='upper left')
ax.grid(True, alpha=0.2)

plt.tight_layout()
fig.savefig(FIGURES_DIR / 'fig_donor_counts.pdf', bbox_inches='tight', dpi=150)
print("  Saved fig_donor_counts.pdf")
plt.close()


# ── Figure 2: Concentration — top-1 and top-3 donor share ──
fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))

ax = axes[0]
bins = np.arange(0, 1.05, 0.05)
ax.hist(df['top1_share'], bins=bins, edgecolor='k', linewidth=0.5, alpha=0.7, color='steelblue')
ax.axvline(df['top1_share'].median(), color='red', linewidth=1.5, linestyle='--',
           label=f'Median = {df["top1_share"].median():.0%}')
ax.set_xlabel('Top donor share (normalized weight)')
ax.set_ylabel('Count')
ax.set_title('(a) Largest single donor share')
ax.xaxis.set_major_formatter(mticker.PercentFormatter(1.0))
ax.legend(fontsize=8)
ax.grid(True, alpha=0.2)

ax = axes[1]
ax.hist(df['top3_share'], bins=bins, edgecolor='k', linewidth=0.5, alpha=0.7, color='steelblue')
ax.axvline(df['top3_share'].median(), color='red', linewidth=1.5, linestyle='--',
           label=f'Median = {df["top3_share"].median():.0%}')
ax.set_xlabel('Top 3 donors share (normalized weight)')
ax.set_ylabel('Count')
ax.set_title('(b) Top 3 donors combined share')
ax.xaxis.set_major_formatter(mticker.PercentFormatter(1.0))
ax.legend(fontsize=8)
ax.grid(True, alpha=0.2)

plt.tight_layout()
fig.savefig(FIGURES_DIR / 'fig_donor_concentration.pdf', bbox_inches='tight', dpi=150)
print("  Saved fig_donor_concentration.pdf")
plt.close()


# ── Figure 3: Number of donor states and top state share ──
fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))

ax = axes[0]
counts = df['n_donor_states'].value_counts().sort_index()
ax.bar(counts.index, counts.values, color='steelblue', edgecolor='k', linewidth=0.5)
ax.set_xlabel('Number of donor states')
ax.set_ylabel('Number of treated places')
ax.set_title('(a) Geographic dispersion of donors')
ax.grid(True, alpha=0.2, axis='y')

ax = axes[1]
for dtype in ['Wildfire', 'Hurricane', 'Tornado', 'Earthquake']:
    sub = df[df['type'] == dtype]
    if len(sub) == 0:
        continue
    ax.scatter(sub['n_donor_states'], sub['top_state_share'],
               label=dtype, s=30, alpha=0.8,
               color=type_colors[dtype], marker=type_markers[dtype],
               edgecolors='k', linewidth=0.3)
ax.set_xlabel('Number of donor states')
ax.set_ylabel('Weight share of top donor state')
ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
ax.set_title('(b) Top state share vs. donor dispersion')
ax.legend(fontsize=7)
ax.grid(True, alpha=0.2)

plt.tight_layout()
fig.savefig(FIGURES_DIR / 'fig_donor_geography.pdf', bbox_inches='tight', dpi=150)
print("  Saved fig_donor_geography.pdf")
plt.close()


# ── Figure 4: Donor state composition heatmap — one panel per region ──

ABBR_TO_FIPS = {v: k for k, v in FIPS_TO_ABBR.items()}

def get_region(abbr):
    fips = ABBR_TO_FIPS.get(abbr, '')
    return STATE_TO_REGION.get(fips, '')

# Build per-region data: treated states and their donor state shares
REGION_ORDER = ['Midwest', 'West', 'South']
region_data = {}  # region -> (treated_states, donor_labels, heat_matrix)

for region in REGION_ORDER:
    # Treated states in this region
    t_states = sorted([st for st in df['treated_state'].unique()
                       if get_region(st) == region])
    if not t_states:
        continue

    # Collect all donor states for this region's treated places
    d_states = set()
    for _, row in df[df['treated_state'].isin(t_states)].iterrows():
        d_states.update(row['donor_state_shares'].keys())
    d_states = sorted(d_states)

    # Build matrix
    heat = np.zeros((len(t_states), len(d_states)))
    for i, tstate in enumerate(t_states):
        sub = df[df['treated_state'] == tstate]
        agg = Counter()
        for _, row in sub.iterrows():
            for st, share in row['donor_state_shares'].items():
                agg[st] += share
        total = sum(agg.values())
        if total > 0:
            for j, dstate in enumerate(d_states):
                heat[i, j] = agg.get(dstate, 0) / total

    # Filter to donor states contributing >5% somewhere in this region
    significant = np.any(heat > 0.05, axis=0)
    heat_filt = heat[:, significant]
    d_labels = [d_states[j] for j in range(len(d_states)) if significant[j]]

    region_data[region] = (t_states, d_labels, heat_filt)

# Create 3-row figure — manually position axes so every cell is the same size
CELL_SIZE = 0.55   # inches per cell (same across all panels)
LEFT_MARGIN = 1.4  # inches for y-tick labels
TICK_PAD = 0.9     # inches for rotated x-tick labels below each panel
GAP = 0.3          # inches between panels
CBAR_HEIGHT = 0.6  # inches for colorbar area at bottom

regions_present = [r for r in REGION_ORDER if r in region_data]
n_regions = len(regions_present)

# Figure width: widest panel determines it
max_ncols = max(len(region_data[r][1]) for r in regions_present)
fig_width = LEFT_MARGIN + max_ncols * CELL_SIZE + 0.3

# Figure height: sum of all panel heights + tick pads + gaps + colorbar
total_data_height = sum(len(region_data[r][0]) * CELL_SIZE for r in regions_present)
fig_height = total_data_height + n_regions * TICK_PAD + (n_regions - 1) * GAP + CBAR_HEIGHT

fig = plt.figure(figsize=(fig_width, fig_height))

# Position panels from top to bottom
cursor_top = fig_height - 0.1  # start near top

axes = []
for ax_idx, region in enumerate(regions_present):
    t_states, d_labels, heat_filt = region_data[region]
    nrows, ncols = heat_filt.shape

    ax_width_in = ncols * CELL_SIZE
    ax_height_in = nrows * CELL_SIZE

    # Position in figure coordinates (fractions)
    left = LEFT_MARGIN / fig_width
    bottom = (cursor_top - ax_height_in - TICK_PAD) / fig_height
    width = ax_width_in / fig_width
    height = ax_height_in / fig_height

    ax = fig.add_axes([left, bottom, width, height])
    axes.append(ax)

    im = ax.imshow(heat_filt, aspect='equal', cmap='YlOrRd', vmin=0, vmax=0.5)

    ax.set_xticks(range(ncols))
    ax.set_xticklabels(d_labels, rotation=45, ha='right')
    ax.set_yticks(range(nrows))
    ylabels = [f"{st} (n={len(df[df['treated_state']==st])})" for st in t_states]
    ax.set_yticklabels(ylabels)

    ax.set_ylabel(f'{region}', fontweight='bold')

    # Text annotations
    for i in range(nrows):
        for j in range(ncols):
            val = heat_filt[i, j]
            if val > 0.01:
                color = 'white' if val > 0.35 else 'black'
                ax.text(j, i, f'{val:.0%}', ha='center', va='center',
                        fontsize=9, color=color)

    cursor_top -= (ax_height_in + TICK_PAD + GAP)

# Colorbar in top right (white space next to Midwest panel)
# Position: right of the widest data area, vertically aligned with the top panel
top_panel_ncols = len(region_data[regions_present[0]][1])
cbar_left = (LEFT_MARGIN + top_panel_ncols * CELL_SIZE + 1) / fig_width + 0.15
cbar_bottom = (fig_height - 0.1 - TICK_PAD - 0.3) / fig_height  # inside top panel area
cbar_width = (max_ncols * CELL_SIZE * 0.4) / fig_width
cax = fig.add_axes([cbar_left, cbar_bottom, cbar_width, 0.02])
cbar = fig.colorbar(im, cax=cax, orientation='horizontal')
cbar.ax.xaxis.set_major_formatter(mticker.PercentFormatter(1.0, decimals=0))
cbar.set_label('Weight share')

fig.savefig(FIGURES_DIR / 'fig_donor_state_heatmap.pdf', bbox_inches='tight', dpi=150)
print("  Saved fig_donor_state_heatmap.pdf")
plt.close()


# ── Figure 5: Detailed bar chart for CA wildfire places ──
ca_fire_places = df[(df['treated_state'] == 'CA') & (df['type'] == 'Wildfire')].sort_values('display')
if len(ca_fire_places) > 0:
    fig, ax = plt.subplots(figsize=(10, 5))

    y_pos = np.arange(len(ca_fire_places))
    # Get all donor states for CA fires
    ca_donor_states = set()
    for _, row in ca_fire_places.iterrows():
        ca_donor_states.update(row['donor_state_shares'].keys())
    ca_donor_states = sorted(ca_donor_states)

    # Stacked horizontal bars
    left = np.zeros(len(ca_fire_places))
    state_colors = plt.cm.Set3(np.linspace(0, 1, max(len(ca_donor_states), 3)))
    for j, dst in enumerate(ca_donor_states):
        widths = [row['donor_state_shares'].get(dst, 0) for _, row in ca_fire_places.iterrows()]
        ax.barh(y_pos, widths, left=left, height=0.6,
                label=dst, color=state_colors[j], edgecolor='k', linewidth=0.3)
        # Add text for significant shares
        for k, w in enumerate(widths):
            if w > 0.08:
                ax.text(left[k] + w / 2, y_pos[k], f'{dst}\n{w:.0%}',
                        ha='center', va='center', fontsize=7)
        left += widths

    ax.set_yticks(y_pos)
    ax.set_yticklabels([row['display'] for _, row in ca_fire_places.iterrows()], fontsize=8)
    ax.set_xlabel('Share of donor weight by state')
    ax.xaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    ax.set_title('Donor state composition: California wildfire places')
    ax.set_xlim(0, 1.0)
    ax.legend(loc='lower right', fontsize=7, ncol=2, title='Donor state')
    ax.grid(True, alpha=0.2, axis='x')
    ax.invert_yaxis()

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / 'fig_donor_ca_fires.pdf', bbox_inches='tight', dpi=150)
    print("  Saved fig_donor_ca_fires.pdf")
    plt.close()


# ── Figure 6: Histogram of number of nonzero donors ──
fig, ax = plt.subplots()
bins = np.arange(0, df['n_nonzero'].max() + 2, 1)
ax.hist(df['n_nonzero'], bins=bins, edgecolor='k', linewidth=0.5)
ax.axvline(df['n_nonzero'].median(), color='red', linestyle='--',
           label=f'Median = {df["n_nonzero"].median():.1f}')
ax.set_xlabel('Number of nonzero donors')
ax.set_ylabel('Number of treated places')
ax.set_xticks(np.arange(0, 21, 2))
ax.legend()
fig.savefig(FIGURES_DIR / 'fig_donor_count_hist.pdf', bbox_inches='tight', dpi=150)
print("  Saved fig_donor_count_hist.pdf")
plt.close()


print(f"\n{'='*70}")
print("DONE. All figures saved to {FIGURES_DIR}")
print(f"{'='*70}")
