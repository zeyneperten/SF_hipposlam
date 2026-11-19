#!/usr/bin/env python3
"""
Standalone publication plotting script for High-Level RNN Shift-Register experiments.
Default W&B Project: ymaze_HighLevelRNN_v3_100

Analyzes 6 groups (each targeting 5 seeds: 1111, 2222, 3333, 4444, 5555):
  1. dH=16, his=20:  1_shiftreg_det_20mb_see_{seed}_..._h.d.H_16_..._h.i.pol_True
  2. dH=16, his=60:  1_shiftreg_det_60mb_see_{seed}_..._h.d.H_16_..._h.i.pol_True
  3. dH=32, his=20:  1_shiftreg_det_20mb_see_{seed}_..._h.d.H_32_..._h.i.pol_True
  4. dH=32, his=60:  1_shiftreg_det_60mb_see_{seed}_..._h.d.H_32_..._h.i.pol_True
  5. dH=64, his=20:  1_shiftreg_det_20mb_see_{seed}_..._h.d.H_64_..._h.i.pol_True
  6. dH=64, his=60:  1_shiftreg_det_60mb_see_{seed}_..._h.d.H_64_..._h.i.pol_True
"""

import os
import re
import pickle
import argparse
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import wandb

# ==============================================================================
# DEFAULT CONFIGURATION
# ==============================================================================
DEFAULT_ENTITY = 'xiaoxionglin-bernstein-center-freiburg'
DEFAULT_PROJECT = 'ymaze_HighLevelRNN_v3_100'
DEFAULT_CACHE_FILE = 'cache_shiftregister_v3_100.pkl'
DEFAULT_OUTPUT_PREFIX = 'shiftregister_v3_100'

# ==============================================================================
# 1. PUBLICATION PLOTTING STANDARDS & COLOR PALETTE
# ==============================================================================
mpl.rcParams['pdf.fonttype'] = 42
mpl.rcParams['ps.fonttype'] = 42
mpl.rcParams['font.size'] = 9
mpl.rcParams['lines.linewidth'] = 1.2
mpl.rcParams['font.family'] = 'sans-serif'
mpl.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans']
mpl.rcParams['savefig.transparent'] = True
mpl.rcParams['savefig.bbox'] = 'tight'

GROUPS = [
    {
        'key': 'dh16_his20',
        'label': 'dH=16, his=20',
        'color': '#6baed6',  # Medium light blue
    },
    {
        'key': 'dh16_his60',
        'label': 'dH=16, his=60',
        'color': '#08519c',  # Deep dark blue
    },
    {
        'key': 'dh32_his20',
        'label': 'dH=32, his=20',
        'color': '#fdae6b',  # Medium light orange
    },
    {
        'key': 'dh32_his60',
        'label': 'dH=32, his=60',
        'color': '#d94801',  # Deep rust orange
    },
    {
        'key': 'dh64_his20',
        'label': 'dH=64, his=20',
        'color': '#74c476',  # Medium light green
    },
    {
        'key': 'dh64_his60',
        'label': 'dH=64, his=60',
        'color': '#006d2c',  # Deep forest green
    },
]

TARGET_SEEDS = ['1111', '2222', '3333', '4444', '5555']
CONDITION_COLORS = {grp['label']: grp['color'] for grp in GROUPS}

def format_compact_label(label: str, n: int) -> str:
    return f"{label} (n={n})"

def style_axes_and_legend(ax, legend_loc='upper left', bbox_to_anchor=(1.02, 1.0)):
    ax.axes.spines[['top', 'right']].set_visible(False)
    legend = ax.get_legend()
    if legend:
        legend.set_frame_on(False)
        legend.set_bbox_to_anchor(bbox_to_anchor)
        legend.set_loc(legend_loc)
        for text in legend.get_texts():
            text.set_fontsize(8.0)
            text.set_linespacing(0.9)


# ==============================================================================
# 2. DATA EXTRACTION & INTERPOLATION HELPERS
# ==============================================================================
def resample_series(df, step_col, metric_col, target_steps):
    clean = df[[step_col, metric_col]].dropna().sort_values(step_col)
    clean = clean.drop_duplicates(subset=step_col, keep='last')
    if len(clean) < 2 or clean[step_col].nunique() < 2:
        return None
    max_step = clean[step_col].max()
    interp_vals = np.interp(target_steps, clean[step_col].values, clean[metric_col].values)
    interp_vals[target_steps > max_step] = np.nan
    return interp_vals

def fetch_metric_resampled(run, candidate_keys, step_col, target_steps):
    for key in candidate_keys:
        try:
            hist = run.history(keys=[key, step_col], samples=1500, pandas=True)
            if not hist.empty and key in hist.columns and step_col in hist.columns:
                resampled = resample_series(hist, step_col, key, target_steps)
                if resampled is not None:
                    return resampled
        except Exception:
            pass
    return None

def fetch_policy_average_for_seed(run, target_steps, num_policies=4, trials_per_ep=75):
    """
    Extracts policy averages for a single seed run:
      - Trial Length: divided by trials_per_ep = 75 (raw environment steps ~3000 max)
      - Flexibility: custom/flexibility or flexibility
      - High-Reward Hits: custom/highrew_hit or highrew_hit
    """
    policy_tl = []
    policy_hi_hit = []
    policy_flex = []

    for p in range(num_policies):
        step_col = f'{p}/global_step'

        # 1. Trial Length (raw environment steps: len / 75)
        len_col = f'{p}/len/len'
        try:
            hist_tl = run.history(keys=[len_col, step_col], samples=1500, pandas=True)
            if not hist_tl.empty and len_col in hist_tl.columns and step_col in hist_tl.columns:
                hist_tl[f'{p}/trial_len'] = hist_tl[len_col] / float(trials_per_ep)
                tl_interp = resample_series(hist_tl, step_col, f'{p}/trial_len', target_steps)
                if tl_interp is not None:
                    policy_tl.append(tl_interp)
        except Exception:
            pass

        # 2. High-Reward Hits
        hi_keys = [
            f'{p}/custom/highrew_hit',
            f'{p}/highrew_hit',
            f'{p}/custom/highrew_hits',
            f'{p}/custom/highrew_hit_total',
        ]
        hi_interp = fetch_metric_resampled(run, hi_keys, step_col, target_steps)
        if hi_interp is not None:
            policy_hi_hit.append(hi_interp)

        # 3. Flexibility
        flex_keys = [f'{p}/custom/flexibility', f'{p}/flexibility']
        flex_interp = fetch_metric_resampled(run, flex_keys, step_col, target_steps)
        if flex_interp is not None:
            policy_flex.append(flex_interp)

    return {
        'tl': np.nanmean(policy_tl, axis=0) if len(policy_tl) > 0 else None,
        'highrew_hit': np.nanmean(policy_hi_hit, axis=0) if len(policy_hi_hit) > 0 else None,
        'flex': np.nanmean(policy_flex, axis=0) if len(policy_flex) > 0 else None,
    }

def aggregate_metric(seeds_list):
    if not seeds_list:
        return None, None, None, 0
    seeds_arr = np.array(seeds_list)
    n = len(seeds_list)
    valid_n = np.sum(~np.isnan(seeds_arr), axis=0)
    avg = np.nanmean(seeds_arr, axis=0)
    var = np.nanvar(seeds_arr, axis=0, ddof=1) if n > 1 else np.zeros_like(avg)
    sem = np.where(valid_n > 1, np.sqrt(var) / np.sqrt(valid_n), np.zeros_like(var))
    return seeds_arr, avg, sem, n


# ==============================================================================
# 3. ROBUST ORDER-INDEPENDENT RUN CLASSIFIER
# ==============================================================================
def classify_run(run_name, config_dict=None):
    """
    Robust classifier that matches runs regardless of parameter token ordering:
      - Ignores leading experiment index (e.g. 01_, 02_)
      - Requires 'shiftreg' (matches shiftreg, shiftreg_det, 1_shiftreg_det, etc.)
      - Extracts seed in TARGET_SEEDS
      - Requires Policy Gradient: h.i.pol_True
      - Matches buffer length: 20mb vs 60mb
      - Matches dimension dH: 16 vs 32 vs 64 in ANY position
    """
    blob = f"{run_name.lower()} {str(config_dict.get('experiment', '')).lower()}" if config_dict else run_name.lower()

    # 1. Must be shiftreg
    if 'shiftreg' not in blob:
        return None, None

    # 2. Extract 4-digit seed
    seed_match = re.search(r'see_(\d{4})', blob) or re.search(r'seed[=_]?(\d{4})', blob)
    if not seed_match:
        return None, None
    seed = seed_match.group(1)
    if seed not in TARGET_SEEDS:
        return None, None

    # 3. Check Policy Gradient: h.i.pol_True
    is_pg = (
        'h.i.pol_true' in blob
        or 'h.i.pol-true' in blob
        or 'h.i.pol=true' in blob
        or (config_dict and config_dict.get('hl_is_policy') is True)
    )
    if not is_pg:
        return None, None

    # 4. Check memory buffer: 20mb vs 60mb
    if '20mb' in blob:
        his = '20'
    elif '60mb' in blob:
        his = '60'
    else:
        return None, None

    # 5. Check dimension dH: 16, 32, 64 (order-independent)
    if 'h.d.h_16' in blob or 'd.h_16' in blob or 'dh_16' in blob or 'h.d.h-16' in blob:
        dh = '16'
    elif 'h.d.h_32' in blob or 'd.h_32' in blob or 'dh_32' in blob or 'h.d.h-32' in blob:
        dh = '32'
    elif 'h.d.h_64' in blob or 'd.h_64' in blob or 'dh_64' in blob or 'h.d.h-64' in blob:
        dh = '64'
    else:
        return None, None

    group_label = f"dH={dh}, his={his}"
    return group_label, seed


# ==============================================================================
# 4. MAIN WORKFLOW: RETRIEVE, CACHE & PLOT
# ==============================================================================
def run_pipeline(
    entity=DEFAULT_ENTITY,
    project=DEFAULT_PROJECT,
    cache_file=DEFAULT_CACHE_FILE,
    force_refetch=False,
    output_prefix=DEFAULT_OUTPUT_PREFIX,
    max_step=200e6,
    num_points=500,
):
    target_steps = np.linspace(0, max_step, num_points)
    results = {'_target_steps': target_steps}

    # Step A: Load from Cache or Fetch from W&B
    if not force_refetch and os.path.exists(cache_file):
        print(f"Loading cached data from: {cache_file}...")
        with open(cache_file, 'rb') as f:
            results = pickle.load(f)
        target_steps = results.get('_target_steps', target_steps)
        print("Loaded groups from cache:", [k for k in results if not k.startswith('_')])
    else:
        api = wandb.Api(timeout=60)
        full_proj_path = f"{entity}/{project}"
        print(f"Querying W&B project: {full_proj_path}...")
        all_runs = list(api.runs(full_proj_path))
        print(f"Total runs found in project: {len(all_runs)}")

        # Collect unique runs per group and seed (prevent duplicates on restart)
        grouped_runs = {grp['label']: {} for grp in GROUPS}

        for r in all_runs:
            grp_label, seed = classify_run(r.name, r.config)
            if grp_label is not None:
                # Keep run with highest step count or latest updated if restarted
                existing = grouped_runs[grp_label].get(seed)
                if existing is None or r.summary.get('_step', 0) > existing.summary.get('_step', 0):
                    grouped_runs[grp_label][seed] = r

        print("\n--- Discovered Runs per Group ---")
        for grp in GROUPS:
            lbl = grp['label']
            found_seeds = sorted(grouped_runs[lbl].keys())
            print(f"  • {lbl:<25} : {len(found_seeds)}/5 seeds found {found_seeds}")

        # Fetch metrics for each group
        for grp in GROUPS:
            setup_label = grp['label']
            seeds_dict = grouped_runs[setup_label]
            if not seeds_dict:
                print(f"\n[Warning] No matching runs for '{setup_label}'. Skipping.")
                continue

            print(f"\n=== Processing: {setup_label} ({len(seeds_dict)} seeds) ===")
            seed_tl_list = []
            seed_hi_list = []
            seed_fl_list = []
            run_names_list = []

            for seed in sorted(seeds_dict.keys()):
                r = seeds_dict[seed]
                run_names_list.append(r.name)
                print(f"    - Seed {seed}: {r.name}")
                res = fetch_policy_average_for_seed(r, target_steps)
                if res['tl'] is not None:
                    seed_tl_list.append(res['tl'])
                if res['highrew_hit'] is not None:
                    seed_hi_list.append(res['highrew_hit'])
                if res['flex'] is not None:
                    seed_fl_list.append(res['flex'])

            seeds_tl, tl_avg, tl_sem, n_tl = aggregate_metric(seed_tl_list)
            seeds_hi, hi_avg, hi_sem, n_hi = aggregate_metric(seed_hi_list)
            seeds_fl, fl_avg, fl_sem, n_fl = aggregate_metric(seed_fl_list)

            results[setup_label] = {
                'run_names': run_names_list,
                'seeds_found': sorted(seeds_dict.keys()),
                'n_seeds': max(n_tl, n_hi, n_fl),
                'n_seeds_tl': n_tl,
                'seeds_tl': seeds_tl,
                'tl_avg': tl_avg,
                'tl_sem': tl_sem,
                'n_seeds_highrew_hit': n_hi,
                'seeds_highrew_hit': seeds_hi,
                'highrew_hit_avg': hi_avg,
                'highrew_hit_sem': hi_sem,
                'n_seeds_flex': n_fl,
                'seeds_flex': seeds_fl,
                'flex_avg': fl_avg,
                'flex_sem': fl_sem,
            }
            print(f"    -> Extracted {setup_label}: TL seeds={n_tl}, Hits seeds={n_hi}, Flex seeds={n_fl}")

        # Save to cache
        cache_dir = os.path.dirname(cache_file)
        if cache_dir and not os.path.exists(cache_dir):
            os.makedirs(cache_dir, exist_ok=True)
        with open(cache_file, 'wb') as f:
            pickle.dump(results, f)
        print(f"\nAll data successfully cached to: {cache_file}")

    # ==============================================================================
    # 5. PUBLICATION PLOTS (PDF & SVG)
    # ==============================================================================
    step_axis_millions = target_steps / 1e6
    active_setups = [grp['label'] for grp in GROUPS if grp['label'] in results]

    # --- PLOT 1: TRIAL LENGTH (Steps / Trial, ~3000 max) ---
    fig1, ax1 = plt.subplots(figsize=(2.4, 2.2), dpi=300)
    for setup_label in active_setups:
        data = results[setup_label]
        if data.get('tl_avg') is None:
            continue
        col = CONDITION_COLORS.get(setup_label, '#333333')
        n = data.get('n_seeds_tl', data.get('n_seeds', 0))
        lbl = format_compact_label(setup_label, n)

        sem = data.get('tl_sem')
        if sem is None:
            sem = np.zeros_like(data['tl_avg'])

        ax1.plot(step_axis_millions, data['tl_avg'], color=col, lw=1.3, label=lbl)
        ax1.fill_between(
            step_axis_millions,
            np.clip(data['tl_avg'] - sem, 0, None),
            data['tl_avg'] + sem,
            color=col,
            alpha=0.18,
        )

    ax1.set_title("Trial Length", fontsize=11, pad=6)
    ax1.set_ylabel("Steps / Trial", fontsize=10.5)
    ax1.set_xlabel("Environment Steps (M)", fontsize=10.5)
    ax1.set_ylim(0, 3000)
    ax1.set_yticks([0, 1000, 2000, 3000])
    ax1.xaxis.set_major_locator(MaxNLocator(nbins=3, integer=True))
    ax1.tick_params(axis='both', labelsize=9.5)
    ax1.legend(handlelength=1.2, handletextpad=0.4, labelspacing=0.45)
    style_axes_and_legend(ax1)

    tl_pdf = f"{output_prefix}_trial_length.pdf"
    tl_svg = f"{output_prefix}_trial_length.svg"
    plt.savefig(tl_pdf, dpi=300, bbox_inches='tight')
    plt.savefig(tl_svg, dpi=300, bbox_inches='tight')
    plt.close(fig1)
    print(f"Saved: {tl_pdf} and {tl_svg}")

    # --- PLOT 2: FLEXIBILITY (Flexibility Index, -0.1 to 1.05) ---
    fig2, ax2 = plt.subplots(figsize=(2.4, 2.2), dpi=300)
    for setup_label in active_setups:
        data = results[setup_label]
        if data.get('flex_avg') is None:
            continue
        col = CONDITION_COLORS.get(setup_label, '#333333')
        n = data.get('n_seeds_flex', data.get('n_seeds', 0))
        lbl = format_compact_label(setup_label, n)

        sem = data.get('flex_sem')
        if sem is None:
            sem = np.zeros_like(data['flex_avg'])

        ax2.plot(step_axis_millions, data['flex_avg'], color=col, lw=1.3, label=lbl)
        ax2.fill_between(
            step_axis_millions,
            data['flex_avg'] - sem,
            data['flex_avg'] + sem,
            color=col,
            alpha=0.18,
        )

    ax2.set_title("Flexibility", fontsize=11, pad=6)
    ax2.set_ylabel("Flexibility Index", fontsize=10.5)
    ax2.set_xlabel("Environment Steps (M)", fontsize=10.5)
    ax2.set_ylim(-0.1, 1.05)
    ax2.set_yticks([0, 0.5, 1.0])
    ax2.xaxis.set_major_locator(MaxNLocator(nbins=3, integer=True))
    ax2.tick_params(axis='both', labelsize=9.5)
    ax2.legend(handlelength=1.2, handletextpad=0.4, labelspacing=0.45)
    style_axes_and_legend(ax2)

    fl_pdf = f"{output_prefix}_flexibility.pdf"
    fl_svg = f"{output_prefix}_flexibility.svg"
    plt.savefig(fl_pdf, dpi=300, bbox_inches='tight')
    plt.savefig(fl_svg, dpi=300, bbox_inches='tight')
    plt.close(fig2)
    print(f"Saved: {fl_pdf} and {fl_svg}")

    # --- PLOT 3: HIGH REWARD HITS (Hits / Episode, 0 to 75) ---
    fig3, ax3 = plt.subplots(figsize=(2.4, 2.2), dpi=300)
    for setup_label in active_setups:
        data = results[setup_label]
        hi_avg = data.get('highrew_hit_avg', data.get('hit_avg'))
        if hi_avg is None:
            continue
        col = CONDITION_COLORS.get(setup_label, '#333333')
        n = data.get('n_seeds_highrew_hit', data.get('n_seeds_hit', data.get('n_seeds', 0)))
        lbl = format_compact_label(setup_label, n)

        sem = data.get('highrew_hit_sem', data.get('hit_sem'))
        if sem is None:
            sem = np.zeros_like(hi_avg)

        ax3.plot(step_axis_millions, hi_avg, color=col, lw=1.3, label=lbl)
        ax3.fill_between(
            step_axis_millions,
            np.clip(hi_avg - sem, 0, None),
            hi_avg + sem,
            color=col,
            alpha=0.18,
        )

    ax3.set_title("High Reward Hits", fontsize=11, pad=6)
    ax3.set_ylabel("Hits / Episode", fontsize=10.5)
    ax3.set_xlabel("Environment Steps (M)", fontsize=10.5)
    ax3.set_ylim(0, 75)
    ax3.set_yticks([0, 25, 50, 75])
    ax3.xaxis.set_major_locator(MaxNLocator(nbins=3, integer=True))
    ax3.tick_params(axis='both', labelsize=9.5)
    ax3.legend(handlelength=1.2, handletextpad=0.4, labelspacing=0.45)
    style_axes_and_legend(ax3)

    hi_pdf = f"{output_prefix}_highrew_hits.pdf"
    hi_svg = f"{output_prefix}_highrew_hits.svg"
    plt.savefig(hi_pdf, dpi=300, bbox_inches='tight')
    plt.savefig(hi_svg, dpi=300, bbox_inches='tight')
    plt.close(fig3)
    print(f"Saved: {hi_pdf} and {hi_svg}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Plot HLRNN Shift-Register publication figures.")
    parser.add_argument('--entity', type=str, default=DEFAULT_ENTITY, help='W&B entity/username')
    parser.add_argument('--project', type=str, default=DEFAULT_PROJECT, help='W&B project name')
    parser.add_argument('--cache-file', type=str, default=DEFAULT_CACHE_FILE, help='Path to local pickle cache')
    parser.add_argument('--force-refetch', action='store_true', help='Force re-fetch from W&B')
    parser.add_argument('--prefix', type=str, default=DEFAULT_OUTPUT_PREFIX, help='Output files prefix')
    args = parser.parse_args()

    run_pipeline(
        entity=args.entity,
        project=args.project,
        cache_file=args.cache_file,
        force_refetch=args.force_refetch,
        output_prefix=args.prefix,
    )
