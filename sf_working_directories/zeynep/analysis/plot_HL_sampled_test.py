import csv
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# -------------------------------------------------------------
# Models to compare (all paths initiated from train_dir)
# -------------------------------------------------------------
MODELS = {
    "LSTM PG": "train_dir/hl_bandit/lstm_dh8_pg_seed7",
    "LSTM Q (tau=0.2)": "train_dir/hl_bandit/lstm_dh8_q_seed7",
    "Shift Register PG": "train_dir/hl_bandit/shift_register_dh9_pg_seed7",
    "Shift Register Q (tau=0.2)": "train_dir/hl_bandit/shift_register_dh9_q_seed7",
    "MLP PG": "train_dir/mlp_pg_seed7_v2",
    "MLP Q (tau=0.2)": "train_dir/mlp_q_tau02_seed7",
    "Multiplicative PG": "train_dir/multiplicative_pg_seed7",
    "Multiplicative Q (tau=0.2)": "train_dir/multiplicative_q_tau02_seed7",
    "Additive Q (tau=1.0)": "train_dir/xiao_pilot_seed7",
}

# -------------------------------------------------------------
# Distinct, publication-grade color palette (9 models)
# -------------------------------------------------------------
COLORS = {
    "LSTM PG": "#7F7F7F",  # Gray
    "LSTM Q (tau=0.2)": "#1F77B4",  # Steel Blue
    "Shift Register PG": "#2CA02C",  # Forest Green
    "Shift Register Q (tau=0.2)": "#D62728",  # Crimson
    "MLP PG": "#9467BD",  # Muted Purple
    "MLP Q (tau=0.2)": "#E377C2",  # Rose / Pink
    "Multiplicative PG": "#FF7F0E",  # Vivid Orange
    "Multiplicative Q (tau=0.2)": "#17BECF",  # Cyan / Teal
    "Additive Q (tau=1.0)": "#8C564B",  # Xiao Brown Baseline
}


def compute_omissions_before_switch(eval_path: Path, omission_rate: float):
  """Measures the actual cumulative omissions (losses) accumulated on an arm

  from the moment the agent enters it until it switches arms.
  """
  trials_file = eval_path / "sampled_trials.csv"
  if trials_file.is_file():
    try:
      df = pd.read_csv(trials_file)
      all_omissions = []
      for sess in df["session"].unique():
        sdf = df[df["session"] == sess].sort_values("trial")
        current_arm = None
        omissions_on_arm = 0

        for r in sdf.to_dict("records"):
          chosen = r["chosen_arm"]
          rew = float(r["reward"])

          if current_arm is None:
            current_arm = chosen
            omissions_on_arm = 1 if rew == 0.0 else 0
            continue

          if chosen != current_arm:
            # Agent decided to switch arms! Record total misses on the arm it just left
            if omissions_on_arm > 0:
              all_omissions.append(omissions_on_arm)
            current_arm = chosen
            omissions_on_arm = 1 if rew == 0.0 else 0
          else:
            # Stayed on the same arm: accumulate any omissions
            if rew == 0.0:
              omissions_on_arm += 1

      if all_omissions:
        return float(np.mean(all_omissions))
    except Exception as e:
      print(f"Warning reading CSV in {eval_path}: {e}")

  # Fallback to theoretical expectation 1 / P(Switch | Omission) if CSV is missing
  if omission_rate and omission_rate > 0:
    return 1.0 / omission_rate
  return None

fig, axes = plt.subplots(2, 2, figsize=(16, 11))

session_accuracies = {}
omission_rates = {}
avg_omissions = {}

for name, path_str in MODELS.items():
    path = Path(path_str)
    eval_file = path / "evaluation.json"
    if not eval_file.is_file():
        print(f"Skipping {name}: {eval_file} not found")
        continue

    with open(eval_file) as f:
        data = json.load(f)

    sampled = data.get("sampled", {})
    color = COLORS.get(name, "#333333")

    # -------------------------------------------------------------
    # Panel 1: Post-Reversal Adaptation Curve (Sampled)
    # -------------------------------------------------------------
    actual_curve = [
        item["high_arm_accuracy"]
        for item in sampled.get("actual_switch_curve", [])
        if item.get("high_arm_accuracy") is not None
    ]
    if actual_curve:
        axes[0, 0].plot(
            range(len(actual_curve)),
            actual_curve,
            marker="o",
            markersize=4.5,
            linewidth=1.8,
            label=name,
            color=color,
            alpha=0.9,
        )

    # -------------------------------------------------------------
    # Panel 2: Within-Block Evidence Accumulation (Sampled)
    # -------------------------------------------------------------
    nominal_curve = [
        item["high_arm_accuracy"]
        for item in sampled.get("nominal_block_curve", [])
        if item.get("high_arm_accuracy") is not None
    ]
    if nominal_curve:
        axes[0, 1].plot(
            range(len(nominal_curve)),
            nominal_curve,
            marker="s",
            markersize=4.5,
            linewidth=1.8,
            label=name,
            color=color,
            alpha=0.9,
        )

    # -------------------------------------------------------------
    # Data Collection for Panels 3 & 4
    # -------------------------------------------------------------
    # Omission switch rate: P(Switch | No Reward on same high arm)
    clean_name = name.replace(" (Champion)", "").replace(" (Additive Q)", "")

    omission_rate = sampled.get("arm_change_after_omission_same_context")
    if omission_rate is not None:
      omission_rates[clean_name] = omission_rate
      avg_omissions[clean_name] = compute_omissions_before_switch(
          path, omission_rate
      )

    # Per-session accuracies across the 128 held-out sessions
    sessions = sampled.get("sessions", [])
    if sessions:
        session_accuracies[name] = [s["high_arm_accuracy"] for s in sessions if "high_arm_accuracy" in s]

# -----------------------------------------------------------------
# Panel 3: Omission Sensitivity & Omissions to Switch
# -----------------------------------------------------------------
if omission_rates:
  names = list(omission_rates.keys())
  rates = list(omission_rates.values())
  x_pos = np.arange(len(names))
  bar_colors = [COLORS.get(name, "#333333") for name in names]

  bars = axes[1, 0].bar(
      x_pos,
      rates,
      width=0.55,
      color=bar_colors,
      alpha=0.85,
      edgecolor="black",
      linewidth=0.8,
  )
  axes[1, 0].set_xticks(x_pos)
  axes[1, 0].set_xticklabels(names, rotation=30, ha="right", fontsize=9)
  axes[1, 0].set_ylabel("P(Switch Arm | Omission)", fontsize=11)
  axes[1, 0].set_title(
      "Omission Response & Avg. Omissions Needed to Switch", fontsize=12
  )
  axes[1, 0].axhline(
      0.20,
      color="gray",
      linestyle="--",
      alpha=0.7,
      label="Ideal Bayesian Threshold (~0.20)",
  )

  max_rate = max(rates) if rates else 0.5
  axes[1, 0].set_ylim(0, max(0.65, max_rate * 1.35))
  axes[1, 0].grid(axis="y", linestyle=":", alpha=0.6)
  axes[1, 0].legend(loc="upper right", fontsize=8.5)

  # Write on top of each bar: Percentage + (Avg Omissions to Switch)
  for bar, name in zip(bars, names):
    yval = bar.get_height()
    om = avg_omissions.get(name)
    if om is not None:
      label_text = f"{yval:.1%}\n({om:.1f} omits)"
    else:
      label_text = f"{yval:.1%}"

    axes[1, 0].text(
      bar.get_x() + bar.get_width() / 2,
      yval + 0.012,
      label_text,
      ha="center",
      va="bottom",
      fontsize=8,
      fontweight="semibold",
    )
    
# -----------------------------------------------------------------
# Panel 4: Distribution across 128 Held-Out Sessions (Reliability)
# -----------------------------------------------------------------
if session_accuracies:
    labels = list(session_accuracies.keys())
    data_to_plot = [session_accuracies[l] for l in labels]

    box = axes[1, 1].boxplot(data_to_plot, patch_artist=True, labels=labels, widths=0.55)
    for patch, label in zip(box["boxes"], labels):
        patch.set_facecolor(COLORS.get(label, "#dddddd"))
        patch.set_alpha(0.75)

    axes[1, 1].set_xticklabels(labels, rotation=30, ha="right", fontsize=9)
    axes[1, 1].set_ylabel("Sampled High-Arm Accuracy", fontsize=11)
    axes[1, 1].set_title("Cross-Session Reliability (128 Held-Out Sessions)", fontsize=12)
    axes[1, 1].axhline(0.5, color="gray", linestyle=":", label="Chance (50%)")
    axes[1, 1].axhline(0.775, color="purple", linestyle="--", alpha=0.8, label="WS-LS Baseline (77.5%)")
    axes[1, 1].grid(axis="y", linestyle=":", alpha=0.6)
    axes[1, 1].legend(loc="lower right", fontsize=8.5)

# -----------------------------------------------------------------
# Formatting Panels 1 & 2 (Adaptation & Block Accumulation)
# -----------------------------------------------------------------
axes[0, 0].set_title("Post-Reversal Adaptation Curve (Sampled Policy)", fontsize=12)
axes[0, 0].set_xlabel("Trials Since Actual Reversal", fontsize=11)
axes[0, 0].set_ylabel("P(High Arm Choice)", fontsize=11)
axes[0, 0].axhline(0.5, color="gray", linestyle=":", label="Chance (50%)")
axes[0, 0].set_ylim(0.2, 1.0)
axes[0, 0].grid(True, linestyle=":", alpha=0.6)
axes[0, 0].legend(loc="lower right", fontsize=8, ncol=2)

axes[0, 1].set_title("Nominal Block Evidence Accumulation (Sampled Policy)", fontsize=12)
axes[0, 1].set_xlabel("Trial in Block (0 to 14)", fontsize=11)
axes[0, 1].set_ylabel("P(High Arm Choice)", fontsize=11)
axes[0, 1].axhline(0.5, color="gray", linestyle=":", label="Chance (50%)")
axes[0, 1].set_ylim(0.2, 1.0)
axes[0, 1].grid(True, linestyle=":", alpha=0.6)
axes[0, 1].legend(loc="lower right", fontsize=8, ncol=2)

plt.tight_layout()
plt.savefig("sampled_comparison_all_models.svg", dpi=300)
plt.savefig("sampled_comparison_all_models.pdf", dpi=300)
plt.savefig("sampled_comparison_all_models.png", dpi=300)
print("Saved 9-model comparison to sampled_comparison_all_models.[svg|pdf|png]")