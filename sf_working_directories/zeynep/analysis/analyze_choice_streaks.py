#!/usr/bin/env python3
"""
analyze_choice_streaks.py

Analyzes trial-by-trial choices, rewards, and consecutive streaks.
Strictly checks 15-trial block boundaries and inspects 'instr'/'context'
to detect whether each 15-trial block INVERTED (1 -> 2 or 2 -> 1)
or remained UNCHANGED (1 -> 1 or 2 -> 2).

Clips to max 75 trials (Episode 1: 5 blocks x 15 trials).
"""

import argparse
import json
import os
import pathlib
import sys
import traceback
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")  # Headless cluster safe, prevents X11 hangs
import matplotlib.pyplot as plt

# Publication standard rcParams from figure_making_functions.ipynb
mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42
mpl.rcParams["font.size"] = 8
mpl.rcParams["axes.labelsize"] = 7.5
mpl.rcParams["xtick.labelsize"] = 7
mpl.rcParams["ytick.labelsize"] = 7
mpl.rcParams["legend.fontsize"] = 7
mpl.rcParams["lines.linewidth"] = 0.9
mpl.rcParams["savefig.transparent"] = True
mpl.rcParams["font.family"] = "sans-serif"
mpl.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]
mpl.rcParams["savefig.bbox"] = "tight"


def parse_trials_from_telemetry(csv_path: str) -> pd.DataFrame:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Telemetry CSV not found: {csv_path}")

    print(f"Reading telemetry CSV: {csv_path}", flush=True)
    df = pd.read_csv(csv_path)
    print(f"Total raw steps loaded: {len(df):,}", flush=True)

    trials = []
    trial_counter = 0

    info_vals = df["info"].tolist() if "info" in df.columns else []
    frame_vals = df["frame"].tolist() if "frame" in df.columns else list(range(len(df)))
    ctx_vals = df["context"].tolist() if "context" in df.columns else None
    instr_vals = df["instr"].tolist() if "instr" in df.columns else None

    # Fast iteration over records
    for idx, info_val in enumerate(info_vals):
        if not isinstance(info_val, str) or "{" not in info_val:
            continue

        try:
            info = json.loads(info_val)
        except Exception:
            continue

        hi_hit = bool(info.get("highrew_hit", False))
        hi_miss = bool(info.get("highrew_miss", False))
        lo_hit = bool(info.get("lowrew_hit", False))
        lo_miss = bool(info.get("lowrew_miss", False))

        # Outcome pulse upon touching arm goal
        if hi_hit or hi_miss or lo_hit or lo_miss:
            trial_counter += 1
            chose_high = int(hi_hit or hi_miss)
            rewarded = int(hi_hit or lo_hit)

            # Resolve active context / instruction
            ctx = 1
            if ctx_vals is not None and not pd.isna(ctx_vals[idx]):
                ctx = int(ctx_vals[idx])
            elif instr_vals is not None and not pd.isna(instr_vals[idx]):
                ctx = int(instr_vals[idx])
            else:
                for k in ["context", "inst_block", "INSTR", "instr"]:
                    val = info.get(k)
                    if val is not None:
                        try:
                            ctx = int(val)
                            break
                        except (ValueError, TypeError):
                            pass

            frame_num = frame_vals[idx] if idx < len(frame_vals) else idx
            trials.append({
                "trial_idx": trial_counter,
                "frame": int(frame_num),
                "context": ctx,
                "chose_high_arm": chose_high,
                "rewarded": rewarded,
                "outcome": (
                    "High-Rew Hit (+10)" if hi_hit else
                    "High-Rew Miss (0)" if hi_miss else
                    "Low-Rew Hit (+10)" if lo_hit else
                    "Low-Rew Miss (0)"
                ),
            })

    trial_df = pd.DataFrame(trials)
    print(f"Successfully extracted: {len(trial_df)} completed choice trials.", flush=True)
    return trial_df


def compute_streaks(choices: np.ndarray) -> np.ndarray:
    streaks = []
    curr = 0
    for c in choices:
        if c == 1:
            curr += 1
        else:
            if curr > 0:
                streaks.append(curr)
            curr = 0
    if curr > 0:
        streaks.append(curr)
    return np.array(streaks) if streaks else np.array([0])


def run_analysis(csv_path: str, output_dir: str = None, block_size: int = 15, max_trials: int = 75):
    if output_dir is None:
        if "fr_ze12-data" in csv_path:
            output_dir = os.path.dirname(csv_path.replace("fr_ze12-data", "fr_ze12-data2"))
        else:
            output_dir = os.path.join(os.path.dirname(csv_path), "analysis_results")

    print(f"Loading from : {csv_path}", flush=True)
    print(f"Saving to    : {output_dir}\n", flush=True)
    pathlib.Path(output_dir).mkdir(parents=True, exist_ok=True)

    # 1. Parse telemetry
    trial_df = parse_trials_from_telemetry(csv_path)
    if len(trial_df) == 0:
        print("[Error] No choice trials detected.", flush=True)
        return

    # Clip to max_trials (default: 75 trials = exactly 1 full episode of 5 blocks x 15 trials)
    if max_trials is not None and max_trials > 0 and len(trial_df) > max_trials:
        print(f"\n[Info] Clipping from {len(trial_df)} to first {max_trials} trials (Episode 1: {max_trials // block_size} blocks x {block_size} trials).", flush=True)
        print(f"       Dropping remaining {len(trial_df) - max_trials} trials from subsequent episode.", flush=True)
        trial_df = trial_df.iloc[:max_trials].copy()

    n_trials = len(trial_df)

    # Add block and within-block trial indexing
    trial_df["block"] = ((trial_df["trial_idx"] - 1) // block_size) + 1
    trial_df["trial_in_block"] = ((trial_df["trial_idx"] - 1) % block_size) + 1

    # Save trial table
    trials_csv_path = os.path.join(output_dir, "trial_by_trial_choices.csv")
    trial_df.to_csv(trials_csv_path, index=False)
    print(f"Saved trial data: {trials_csv_path}", flush=True)

    choices = trial_df["chose_high_arm"].to_numpy()
    rewarded = trial_df["rewarded"].to_numpy()
    raw_contexts = trial_df["context"].to_numpy()

    # 2. Block evaluation (Strictly incrementing by 15 trials)
    num_blocks = n_trials // block_size
    print(f"\n=======================================================", flush=True)
    print(f"  BLOCK ANALYSIS (Episode 1: {num_blocks} Blocks x {block_size} Trials)", flush=True)
    print(f"  Total Trials: {n_trials} -> {num_blocks} full blocks", flush=True)
    print(f"=======================================================", flush=True)

    block_info = []
    for b in range(num_blocks):
        b_start = b * block_size
        b_end = (b + 1) * block_size
        b_choices = choices[b_start:b_end]
        
        # Dominant context in this 15-trial block
        b_ctx = int(pd.Series(raw_contexts[b_start:b_end]).mode()[0])
        b_acc = np.mean(b_choices) * 100
        b_streaks = compute_streaks(b_choices)

        block_info.append({
            "block_num": b + 1,
            "start_trial": b_start + 1,
            "end_trial": b_end,
            "context": b_ctx,
            "accuracy": b_acc,
            "max_streak": np.max(b_streaks),
            "mean_streak": np.mean(b_streaks),
        })

    # Print clean block summary & detect transitions
    transitions = []
    print(f"{'Block':<7} | {'Trials':<11} | {'Context (instr)':<16} | {'Status':<16} | {'Accuracy':<10} | {'Max Streak'}", flush=True)
    print("-" * 75, flush=True)

    for i, b in enumerate(block_info):
        if i == 0:
            status = "START"
        else:
            prev_ctx = block_info[i - 1]["context"]
            curr_ctx = b["context"]
            if prev_ctx != curr_ctx:
                status = f"INVERTED ({prev_ctx}->{curr_ctx})"
                flipped = True
            else:
                status = f"SAME ({curr_ctx}->{curr_ctx})"
                flipped = False
            
            transitions.append({
                "boundary_trial": b["start_trial"] - 0.5,
                "trial_num": b["start_trial"] - 1,
                "flipped": flipped,
                "from_ctx": prev_ctx,
                "to_ctx": curr_ctx,
                "label": f"INVERTED ({prev_ctx}->{curr_ctx})" if flipped else f"UNCHANGED ({curr_ctx}->{curr_ctx})"
            })

        print(f"Block {b['block_num']:<2} | {b['start_trial']:>2}-{b['end_trial']:<6} | Context {b['context']:<9} | {status:<16} | {b['accuracy']:>6.1f}%    | {b['max_streak']} trials", flush=True)

    print("-" * 75, flush=True)
    print("\n--- DETECTED 15-TRIAL BLOCK TRANSITIONS ---", flush=True)
    for trans in transitions:
        tag = "🔴 INVERTED" if trans["flipped"] else "⚪ UNCHANGED"
        print(f"  • After Trial {trans['trial_num']:2d}: {tag} (Context {trans['from_ctx']} -> {trans['to_ctx']})", flush=True)

    # 3. Plotting - Publication Standard (figure_making_functions.ipynb)
    fig, axes = plt.subplots(3, 1, figsize=(3.3, 3.4), dpi=300)

    trial_indices = np.arange(1, n_trials + 1)
    ctx_colors = {1: "#3498db", 2: "#e67e22"}
    xticks = sorted(list(set([1] + [b * block_size for b in range(1, num_blocks + 1)] + [n_trials])))

    def add_decorations(ax):
        for b in block_info:
            c = ctx_colors.get(b["context"], "#cccccc")
            ax.axvspan(b["start_trial"] - 0.5, b["end_trial"] + 0.5, color=c, alpha=0.06)

        for trans in transitions:
            line_col = "#c0392b" if trans["flipped"] else "#7f8c8d"
            line_style = "--" if trans["flipped"] else ":"
            ax.axvline(trans["boundary_trial"], color=line_col, linestyle=line_style, lw=0.75, zorder=2)

    # Panel a: Trial raster
    ax1 = axes[0]
    add_decorations(ax1)
    for b in block_info:
        mid_x = (b["start_trial"] + b["end_trial"]) / 2
        ax1.text(mid_x, 1.15, f"B{b['block_num']}", ha="center", va="bottom", fontsize=6.5, color="#555555")

    ax1.step(trial_indices, choices, where="mid", color="#555555", lw=0.7, alpha=0.4, zorder=1)
    rew_mask = (rewarded == 1)
    unrew_mask = (rewarded == 0)
    ax1.scatter(trial_indices[rew_mask], choices[rew_mask], color="#27ae60", s=14, label="Hit", zorder=3)
    ax1.scatter(trial_indices[unrew_mask], choices[unrew_mask], facecolors="none", edgecolors="#c0392b", s=14, lw=0.8, label="Miss", zorder=3)

    ax1.set_xticks(xticks)
    ax1.set_xticklabels([])
    ax1.set_yticks([0, 1])
    ax1.set_yticklabels(["Low", "High"])
    ax1.set_xlim(0.5, n_trials + 0.5)
    ax1.set_title("a  Trial choices", loc="left", fontsize=8.5, fontweight="bold", pad=2)
    ax1.legend(frameon=False, bbox_to_anchor=[1.02, 1], loc="upper left", handletextpad=0.2, borderaxespad=0.2)
    ax1.spines[["top", "right"]].set_visible(False)

    # Panel b: Cumulative choices
    ax2 = axes[1]
    add_decorations(ax2)
    ax2.plot(trial_indices, np.cumsum(choices), color="#2980b9", lw=1.1, label="High arm")
    ax2.plot(trial_indices, np.cumsum(1 - choices), color="#7f8c8d", lw=1.1, linestyle="--", label="Low arm")
    ax2.set_xticks(xticks)
    ax2.set_xlim(0.5, n_trials + 0.5)
    ax2.set_xlabel("Trial")
    ax2.set_ylabel("Choices")
    ax2.set_title("b  Cumulative choices", loc="left", fontsize=8.5, fontweight="bold", pad=2)
    ax2.legend(frameon=False, bbox_to_anchor=[1.02, 1], loc="upper left", handletextpad=0.2, borderaxespad=0.2)
    ax2.spines[["top", "right"]].set_visible(False)

    # Panel c: Consecutive streaks histogram
    ax3 = axes[2]
    streaks = compute_streaks(choices)
    max_s = max(int(np.max(streaks)), 1)
    bins = np.arange(0.5, max_s + 1.5, 1)
    ax3.hist(streaks, bins=bins, color="#27ae60", edgecolor="none", rwidth=0.75)
    med = np.median(streaks)
    ax3.axvline(med, color="#e67e22", linestyle="--", lw=0.9, label=f"Median ({int(med)})")
    ax3.set_xlabel("Streak length")
    ax3.set_ylabel("Count")
    ax3.set_title("c  Streak distribution", loc="left", fontsize=8.5, fontweight="bold", pad=2)
    ax3.legend(frameon=False, bbox_to_anchor=[1.02, 1], loc="upper left", handletextpad=0.2, borderaxespad=0.2)
    ax3.spines[["top", "right"]].set_visible(False)

    plt.tight_layout(pad=0.4, h_pad=0.7)

    save_kwargs = dict(dpi=300, transparent=True, bbox_inches="tight")
    png_path = os.path.join(output_dir, "choice_streaks_15trial_blocks.png")
    svg_path = os.path.join(output_dir, "choice_streaks_15trial_blocks.svg")
    pdf_path = os.path.join(output_dir, "choice_streaks_15trial_blocks.pdf")

    plt.savefig(png_path, **save_kwargs)
    plt.savefig(svg_path, format="svg", **save_kwargs)
    plt.savefig(pdf_path, **save_kwargs)
    plt.close(fig)

    print(f"\nSaved figures to:\n  {png_path}\n  {svg_path}\n  {pdf_path}", flush=True)


def main():
    default_csv = (
        "/work/classic/fr_ze12-data/ymaze_CTRL/norew_INSTR/new_modulate/sigmoid_run2_grid/train_dir/"
        "sigmoid_norew_INSTR/sigmoid_norew_INSTR_/87_sigmoid_norew_INSTR_see_5555_n.i.coe_200_r.sca_1.0_l.rat_2e-05/"
        "telemetry/pose_20261012_230313.csv"
    )

    parser = argparse.ArgumentParser(description="Analyze choices and streaks with 15-trial block transitions.")
    parser.add_argument("--csv", type=str, default=default_csv, help="Path to telemetry pose CSV.")
    parser.add_argument("--output_dir", type=str, default=None, help="Output directory (defaults to fr_ze12-data2).")
    parser.add_argument("--block_size", type=int, default=15, help="Number of trials per block (default: 15).")
    parser.add_argument("--max_trials", type=int, default=75, help="Maximum trials to analyze (default: 75, exactly 1 episode of 5x15 blocks). Use 0 for all.")

    # Allows running safely in Jupyter/IPython without crashing on kernel args:
    args, _ = parser.parse_known_args()

    max_trials = args.max_trials if args.max_trials > 0 else None
    run_analysis(args.csv, args.output_dir, args.block_size, max_trials=max_trials)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n[Error occurred]: {e}", file=sys.stderr, flush=True)
        traceback.print_exc()
