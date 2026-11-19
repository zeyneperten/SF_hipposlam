#!/usr/bin/env python3
"""
Fast standalone extractor: converts existing pose_*.csv into trial_by_trial_choices.csv
No need to re-run simulations or SLURM rollouts!
"""

import json
import os
import pathlib
import sys
import pandas as pd

# Target search roots on the cluster
SEARCH_PATHS = [
    "/work/classic/fr_ze12-data2/outputs/HL_oracle_transfer",
    "/work/classic/fr_ze12-data2/outputs/HL_RNN_raw/mlp_mult",
]

BLOCK_SIZE = 15


def extract_trials_from_pose_csv(csv_path: pathlib.Path, block_size: int = 15) -> pd.DataFrame:
    df = pd.read_csv(csv_path)

    trials = []
    trial_counter = 0

    info_col = df["info"].tolist() if "info" in df.columns else []
    frame_col = df["frame"].tolist() if "frame" in df.columns else list(range(len(df)))
    ctx_col = df["context"].tolist() if "context" in df.columns else None
    mode_col = df["hl_mode"].tolist() if "hl_mode" in df.columns else None
    arm_col = df["chosen_arm"].tolist() if "chosen_arm" in df.columns else None

    for idx, info_str in enumerate(info_col):
        if not isinstance(info_str, str) or "{" not in info_str:
            continue
        try:
            inf = json.loads(info_str)
        except Exception:
            continue

        hi_hit = bool(inf.get("highrew_hit", False))
        hi_miss = bool(inf.get("highrew_miss", False))
        lo_hit = bool(inf.get("lowrew_hit", False))
        lo_miss = bool(inf.get("lowrew_miss", False))

        if hi_hit or hi_miss or lo_hit or lo_miss:
            trial_counter += 1

            # Resolve context
            ctx = 1
            if ctx_col is not None and not pd.isna(ctx_col[idx]):
                ctx = int(ctx_col[idx])
            else:
                for k in ["context", "inst_block", "INSTR", "instr"]:
                    val = inf.get(k)
                    if val is not None:
                        try:
                            ctx = int(val)
                            break
                        except (ValueError, TypeError):
                            pass

            hl_mode = (
                int(mode_col[idx])
                if mode_col is not None and not pd.isna(mode_col[idx])
                else int(inf.get("hl_mode", 0))
            )
            chosen_arm = (
                int(arm_col[idx])
                if arm_col is not None and not pd.isna(arm_col[idx])
                else int(inf.get("chosen_arm", -1))
            )
            frame_val = int(frame_col[idx]) if idx < len(frame_col) else idx

            trials.append(
                {
                    "trial_idx": trial_counter,
                    "frame": frame_val,
                    "context": ctx,
                    "chose_high_arm": int(hi_hit or hi_miss),
                    "rewarded": int(hi_hit or lo_hit),
                    "block": ((trial_counter - 1) // block_size) + 1,
                    "trial_in_block": ((trial_counter - 1) % block_size) + 1,
                    "hl_mode": hl_mode,
                    "chosen_arm": chosen_arm,
                }
            )

    return pd.DataFrame(trials)


def main():
    search_dirs = sys.argv[1:] if len(sys.argv) > 1 else SEARCH_PATHS

    print("\n" + "=" * 80)
    print("  EXTRACTING trial_by_trial_choices.csv FROM EXISTING TELEMETRY")
    print("=" * 80 + "\n")

    total_converted = 0

    for dir_str in search_dirs:
        root_dir = pathlib.Path(dir_str)
        if not root_dir.exists():
            print(f"[Warning] Directory does not exist: {root_dir}")
            continue

        print(f"Scanning: {root_dir} ...")
        pose_files = sorted(root_dir.rglob("pose_*.csv"))
        print(f"  Found {len(pose_files)} pose files.")

        for pose_file in pose_files:
            telemetry_dir = pose_file.parent
            parent_exp_dir = telemetry_dir.parent

            target_csv_1 = telemetry_dir / "trial_by_trial_choices.csv"
            target_csv_2 = parent_exp_dir / "trial_by_trial_choices.csv"

            try:
                trial_df = extract_trials_from_pose_csv(pose_file, block_size=BLOCK_SIZE)
                if trial_df.empty:
                    print(f"  [Warning] No choice trials in {pose_file.name}")
                    continue

                # Save into both telemetry/ and experiment directory
                trial_df.to_csv(target_csv_1, index=False)
                trial_df.to_csv(target_csv_2, index=False)

                num_trials = len(trial_df)
                num_blocks = num_trials // BLOCK_SIZE
                exp_name = parent_exp_dir.name
                print(f"  [Done] {exp_name}: {num_trials} trials ({num_blocks} blocks) saved.")
                total_converted += 1

            except Exception as e:
                print(f"  [Error] Failed to process {pose_file}: {e}")

    print("\n" + "=" * 80)
    print(f"Finished! Successfully generated trial_by_trial_choices.csv for {total_converted} runs.")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()