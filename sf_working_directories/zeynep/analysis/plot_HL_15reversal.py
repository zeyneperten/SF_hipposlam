import os
import re
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ==============================================================================
# 1. PUBLICATION STANDARDS & COLOR PALETTE
# ==============================================================================
mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42
mpl.rcParams["font.size"] = 9
mpl.rcParams["lines.linewidth"] = 1.4
mpl.rcParams["savefig.transparent"] = True
mpl.rcParams["savefig.bbox"] = "tight"

BASE_DIR = Path("/work/classic/fr_ze12-data2/outputs/HL_RNN_raw/mlp_mult")

ARCHITECTURES = {
    "MLP PG": [
        "00_1_mlp_see_1111_h.tau_0.2_h.i.pol_True",
        "02_1_mlp_see_2222_h.tau_0.2_h.i.pol_True",
        "04_1_mlp_see_3333_h.tau_0.2_h.i.pol_True",
        "06_1_mlp_see_4444_h.tau_0.2_h.i.pol_True",
        "08_1_mlp_see_5555_h.tau_0.2_h.i.pol_True",
    ],
    "MULT PG": [
        "00_1_multiplicative_see_1111_h.tau_0.2_h.i.pol_True",
        "02_1_multiplicative_see_2222_h.tau_0.2_h.i.pol_True",
        "04_1_multiplicative_see_3333_h.tau_0.2_h.i.pol_True",
        "06_1_multiplicative_see_4444_h.tau_0.2_h.i.pol_True",
        "08_1_multiplicative_see_5555_h.tau_0.2_h.i.pol_True",
    ],
}


STYLES = {
    "MLP PG": {"color": "#1F77B4", "linestyle": "-", "marker": "o"},
    "MULT PG": {"color": "#17BECF", "linestyle": "--", "marker": "^"},
}

INDIVIDUAL_PALETTES = {
    "MLP PG": [
        "#08306b",  # Dark Navy
        "#2171b5",  # Classic Royal Blue
        "#4292c6",  # Medium Sky Blue
        "#5c6bc0",  # Indigo
        "#807dba",  # Lavender Purple
    ],
    "MULT PG": [
        "#004d40",  # Dark Teal / Pine
        "#00897b",  # Deep Teal
        "#00bcd4",  # Cyan
        "#2ca02c",  # Vivid Green
        "#81c784",  # Light Sage Green
    ],
}

# Individual markers for distinguishing seeds within an architecture
SEED_MARKERS = ["o", "s", "^", "D", "v", "p", "P", "X", "h"]

BLOCK_LEN = 15


# ==============================================================================
# 2. DATA PROCESSING & METRIC COMPUTATION
# ==============================================================================
def process_single_file(file_path: Path) -> pd.DataFrame:
    """Loads and computes arm-switch and omission metrics for a single experiment."""
    df = pd.read_csv(file_path)

    if "trial_in_block" in df.columns:
        df["trial_in_blk"] = df["trial_in_block"] - 1
    else:
        df["trial_in_blk"] = (df["trial_idx"] - 1) % BLOCK_LEN

    arm_col = df["chosen_arm"]

    df["arm"] = arm_col
    df["prev_arm"] = df["arm"].shift(1)
    df["prev_rew"] = df["rewarded"].shift(1)
    df["prev_high"] = df["chose_high_arm"].shift(1)

    df["changed_arm"] = (df["arm"] != df["prev_arm"]).astype(int)
    df["prev_omission_high"] = (df["prev_high"] == 1) & (df["prev_rew"] == 0)

    df.loc[df.index[0], "changed_arm"] = 0
    df.loc[df.index[0], "prev_omission_high"] = False
    return df


def compute_dynamics(df: pd.DataFrame, min_omissions: int = 2):
    """Computes overall switch rate and omission sensitivity across 0..14 trial positions."""
    p_switch_overall = []
    p_switch_omission = []
    trials_range = range(BLOCK_LEN)

    for t in trials_range:
        sub = df[df["trial_in_blk"] == t]
        if len(sub) == 0:
            p_switch_overall.append(np.nan)
            p_switch_omission.append(np.nan)
            continue

        p_switch_overall.append(sub["changed_arm"].mean())

        omiss_sub = sub[sub["prev_omission_high"] == True]
        if len(omiss_sub) >= min_omissions:
            p_switch_omission.append(omiss_sub["changed_arm"].mean())
        else:
            p_switch_omission.append(np.nan)

    return list(trials_range), p_switch_overall, p_switch_omission


def extract_seed_label(exp_name: str) -> str:
    """Extracts clean seed tag from run directory name."""
    m = re.search(r"see(?:d)?_(\d+)", exp_name)
    return f"seed {m.group(1)}" if m else exp_name[:15]


def format_axes(axes):
    """Applies common publication formatting to the two panels."""
    axes[0].set_title("A: Overall Switch Probability\nvs. Trial in Block", fontsize=10.5, pad=6)
    axes[0].set_xlabel("Trial in Block (0 to 14)", fontsize=10)
    axes[0].set_ylabel("P(Switch Arm)", fontsize=10)
    axes[0].axvline(14, color="gray", linestyle=":", alpha=0.7, label="Block Boundary")
    axes[0].set_ylim(0, 1.0)
    axes[0].spines[["top", "right"]].set_visible(False)

    axes[1].set_title("B: Omission Sensitivity:\nP(Switch | Omission)", fontsize=10.5, pad=6)
    axes[1].set_xlabel("Trial in Block (0 to 14)", fontsize=10)
    axes[1].set_ylabel("P(Switch Arm | Prior Omission)", fontsize=10)
    axes[1].axvline(14, color="gray", linestyle=":", alpha=0.7)
    axes[1].axhline(0.20, color="purple", linestyle="--", alpha=0.7, linewidth=1.2, label="Bayesian (~0.20)")
    axes[1].set_ylim(0, 1.0)
    axes[1].spines[["top", "right"]].set_visible(False)


# ==============================================================================
# 3. PLOT FUNCTION 1: POOLED DYNAMICS
# ==============================================================================
def plot_pooled(
    architectures=ARCHITECTURES,
    base_dir=BASE_DIR,
    output_prefix=BASE_DIR / "pooled_analysis_HL_15reversal",
    min_omissions=3,
):
    """Plots pooled average dynamics across all runs for each architecture."""
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.2), dpi=300)

    for arch_name, exp_list in architectures.items():
        dfs = []
        loaded_runs = 0
        total_blocks = 0

        for exp in exp_list:
            csv_file = base_dir / exp / "trial_by_trial_choices.csv"
            if csv_file.is_file():
                try:
                    sub_df = process_single_file(csv_file)
                    dfs.append(sub_df)
                    loaded_runs += 1
                    total_blocks += len(sub_df) // BLOCK_LEN
                except Exception as e:
                    print(f"Error reading {csv_file}: {e}")
            else:
                print(f"[Warning] Missing file: {csv_file}")

        if not dfs:
            print(f"Skipping {arch_name}: No data found.")
            continue

        pooled_df = pd.concat(dfs, ignore_index=True)
        print(f"[Pooled] {arch_name}: {loaded_runs} runs | {total_blocks} total blocks ({len(pooled_df)} trials)")

        trials_range, p_switch_overall, p_switch_omission = compute_dynamics(
            pooled_df, min_omissions=min_omissions
        )
        style = STYLES.get(arch_name, {"color": "black", "linestyle": "-"})
        label_str = f"{arch_name} (N={total_blocks} blks)"

        # Panel A
        axes[0].plot(
            trials_range,
            p_switch_overall,
            marker=style.get("marker", "o"),
            markersize=5,
            linewidth=2.0,
            linestyle=style.get("linestyle", "-"),
            color=style["color"],
            label=label_str,
            alpha=0.9,
        )

        # Panel B
        axes[1].plot(
            trials_range,
            p_switch_omission,
            marker=style.get("marker", "s"),
            markersize=5,
            linewidth=2.0,
            linestyle=style.get("linestyle", "-"),
            color=style["color"],
            label=label_str,
            alpha=0.9,
        )

    format_axes(axes)
    axes[0].legend(fontsize=7, frameon=False, loc="upper right")
    axes[1].legend(fontsize=7, frameon=False, loc="upper right")
    plt.tight_layout()

    out_path = Path(output_prefix)
    plt.savefig(out_path.with_suffix(".svg"), dpi=300)
    plt.savefig(out_path.with_suffix(".pdf"), dpi=300)
    print(f"Saved pooled plot to:\n  {out_path.with_suffix('.svg')}\n  {out_path.with_suffix('.pdf')}\n")
    plt.show()


# ==============================================================================
# 4. PLOT FUNCTION 2: INDIVIDUAL EXPERIMENT RUNS
# ==============================================================================
def plot_individual(
    architectures=ARCHITECTURES,
    base_dir=BASE_DIR,
    output_prefix=BASE_DIR / "individual_runs_analysis_HL_15reversal",
    color_mode="qualitative",  # Options: 'family' (blues vs teals) or 'qualitative' (rainbow/tab10)
    overlay_mean=False,
    min_omissions=2,
):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=300)
    # Global counter for 'qualitative' color palette
    qualitative_colors = plt.cm.tab20.colors
    global_run_idx = 0
    for arch_name, exp_list in architectures.items():
        base_style = STYLES.get(arch_name, {"linestyle": "-"})
        arch_palette = INDIVIDUAL_PALETTES.get(arch_name, qualitative_colors)
        loaded_dfs = []
        for seed_idx, exp in enumerate(exp_list):
            csv_file = base_dir / exp / "trial_by_trial_choices.csv"
            if not csv_file.is_file():
                continue
            try:
                sub_df = process_single_file(csv_file)
            except Exception as e:
                print(f"Error reading {csv_file}: {e}")
                continue
            loaded_dfs.append(sub_df)
            n_blocks = len(sub_df) // BLOCK_LEN
            seed_label = extract_seed_label(exp)
            run_label = f"{arch_name}: {seed_label} ({n_blocks} blks)"
            trials_range, p_switch_overall, p_switch_omission = compute_dynamics(
                sub_df, min_omissions=min_omissions
            )
            # Assign unique color per run
            if color_mode == "family":
                run_color = arch_palette[seed_idx % len(arch_palette)]
            else:
                run_color = qualitative_colors[global_run_idx % len(qualitative_colors)]
            marker = SEED_MARKERS[seed_idx % len(SEED_MARKERS)]
            global_run_idx += 1
            # Panel A: Individual trace
            axes[0].plot(
                trials_range,
                p_switch_overall,
                marker=marker,
                markersize=4.5,
                linewidth=1.3,
                linestyle=base_style.get("linestyle", "-"),
                color=run_color,
                alpha=0.85,
                label=run_label,
            )
            # Panel B: Individual trace
            axes[1].plot(
                trials_range,
                p_switch_omission,
                marker=marker,
                markersize=4.5,
                linewidth=1.3,
                linestyle=base_style.get("linestyle", "-"),
                color=run_color,
                alpha=0.85,
                label=run_label,
            )
        # Optional: Overlay architecture mean as a bold reference curve
        if overlay_mean and loaded_dfs:
            pooled = pd.concat(loaded_dfs, ignore_index=True)
            t_range, mean_overall, mean_omiss = compute_dynamics(pooled, min_omissions=3)
            mean_color = STYLES.get(arch_name, {}).get("color", "black")
            axes[0].plot(t_range, mean_overall, color=mean_color, linewidth=2.8, linestyle="-", label=f"{arch_name} [Mean]")
            axes[1].plot(t_range, mean_omiss, color=mean_color, linewidth=2.8, linestyle="-", label=f"{arch_name} [Mean]")
    format_axes(axes)
    # Position legend outside on the right
    axes[1].legend(
        fontsize=7,
        frameon=False,
        bbox_to_anchor=(1.02, 1.0),
        loc="upper left",
        borderaxespad=0.0,
    )
    plt.tight_layout()
    out_path = Path(output_prefix)
    plt.savefig(out_path.with_suffix(".svg"), dpi=300)
    plt.savefig(out_path.with_suffix(".pdf"), dpi=300)
    print(f"Saved individual plots to:\n  {out_path.with_suffix('.svg')}\n")
    plt.show()


# ==============================================================================
# 5. MASTER DISPATCHER: CHOOSE POOLED OR INDIVIDUAL
# ==============================================================================
def plot_analysis(mode: str = "pooled", **kwargs):
    """
    Main entry point.
    Args:
        mode (str):
            - 'pooled'     : Plots only the architecture-pooled averages.
            - 'individual' : Plots each single run/seed trace directly.
            - 'both'       : Generates and saves both figures.
    """
    mode = mode.lower().strip()
    if mode == "pooled":
        plot_pooled(**kwargs)
    elif mode == "individual":
        plot_individual(**kwargs)
    elif mode == "both":
        print(">>> Generating Pooled Plot...")
        plot_pooled(**kwargs)
        print(">>> Generating Individual Runs Plot...")
        plot_individual(**kwargs)
    else:
        raise ValueError(f"Unknown mode '{mode}'. Choose 'pooled', 'individual', or 'both'.")


# ==============================================================================
# RUN
# ==============================================================================
if __name__ == "__main__":
    # Choose which one you want to run:
    plot_analysis(mode="individual", color_mode="qualitative")  # Options: 'pooled', 'individual', or 'both'