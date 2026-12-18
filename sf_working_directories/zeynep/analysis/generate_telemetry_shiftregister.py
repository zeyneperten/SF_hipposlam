import argparse
import collections
from collections import deque
import datetime
import json
import os
import pathlib
import shutil
import sys
import time

import h5py
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sample_factory.algo.learning.learner import BaseLearner
from sample_factory.algo.sampling.batched_sampling import preprocess_actions
from sample_factory.algo.utils.action_distributions import argmax_actions
from sample_factory.algo.utils.env_info import extract_env_info
from sample_factory.algo.utils.make_env import make_env_func_batched
from sample_factory.algo.utils.rl_utils import make_dones, prepare_and_normalize_obs
from sample_factory.algo.utils.tensor_utils import unsqueeze_tensor
from sample_factory.cfg.arguments import load_from_checkpoint
from sample_factory.model.actor_critic import create_actor_critic
from sample_factory.model.model_utils import get_rnn_size
from sample_factory.utils.attr_dict import AttrDict
from sample_factory.utils.utils import experiment_dir, log
from sf_working_directories.zeynep.dmlab.train_hipposlam import (
    parse_dmlab_args,
    register_dmlab_components,
)
import torch

# ---------------------------------------------------------------------------
# CLI Argument Parsing
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser()
parser.add_argument(
    "--exp_name", type=str, required=True, help="Experiment name"
)
parser.add_argument("--train_dir", type=str, required=True, help="Train dir")
parser.add_argument("--hl_d_H", type=int, default=16, help="d_H dimension")
parser.add_argument(
    "--hl_history_len",
    type=int,
    default=20,
    help="History length (20 or 60)",
)
parser.add_argument(
    "--max_num_frames",
    type=int,
    default=150000,
    help="Number of steps (default 150k)",
)
parser.add_argument("--output_dir", type=str, default=None,
                    help="Second save folder; the run name is appended")
parser.add_argument("--mapname", type=str, default="ymaze_80")
parser.add_argument("--out_root", type=str,
                    default="/work/classic/fr_ze12-data2/outputs/HL_oracle_transfer")
args, _ = parser.parse_known_args()

expname = args.exp_name
train_dir = args.train_dir
hl_d_H = args.hl_d_H
hl_history_len = args.hl_history_len
max_frames = str(args.max_num_frames)
mapname = args.mapname


log.info("=" * 60)
log.info(f"Running Shift Register Telemetry:")
log.info(f"  Exp:         {expname}")
log.info(f"  d_H:         {hl_d_H}")
log.info(f"  history_len: {hl_history_len}")
log.info(f"  max_frames:  {max_frames}")
log.info("=" * 60)


def _ensure_parent(path: pathlib.Path):
  path.parent.mkdir(parents=True, exist_ok=True)


cli = [
    "--algo",
    "APPO",
    "--env",
    mapname,
    "--experiment",
    expname,
    "--train_dir",
    train_dir,
    "--max_num_frames",
    max_frames,
    "--num_envs",
    "8",
    "--dmlab_level_cache_path",
    "./.dmlab_cache",
    "--load_checkpoint_kind",
    "latest",
    "--use_jit",
    "False",
    "--with_pos_obs",
    "True",
    "--no_render",
    "--oracle_context",
    "False",
    "--DG_context_mod",
    "None",
    "--Decoder_context_mod",
    "enter",
    "--hl_DG_mod",
    "sigmoid",
    "--core_name",
    "BypassSS_HighLevelRNN",
    "--reward_scale",
    "0.1",
    "--learning_rate",
    "0.00002",
    "--hl_history_len",
    "20",
    "--hl_K",
    "2",
    "--hl_d_H",
    str(hl_d_H),
    "--hl_dg_from_prev_z",
    "True",
]

cli_dict = {
    "algo": "APPO",
    "experiment": expname,
    "train_dir": train_dir,
    "max_num_frames": max_frames,
    "num_envs": "8",
    "dmlab_level_cache_path": "./.dmlab_cache",
    "load_checkpoint_kind": "latest",
    "no_render": True,
    "use_jit": False,
    "with_pos_obs": True,
    "oracle_context": False,
    "DG_context_mod": "None",
    "Decoder_context_mod": "enter",
    "reward_scale": 0.1,
    "learning_rate": 0.00002,
    "hl_DG_mod": "sigmoid",
    "hl_dg_from_prev_z": True,
}

cfg = parse_dmlab_args(evaluation=True, argv=cli)
cfg.cli_args = cli_dict
register_dmlab_components(cfg=cfg)

cfg = load_from_checkpoint(cfg)
log.info(f"Loaded from config.json: core={cfg.core_name}, rnn_size={cfg.rnn_size}, "
         f"d_H={cfg.hl_d_H}, history_len={cfg.hl_history_len}, env={cfg.env}")

eval_env_frameskip: int = cfg.env_frameskip
render_action_repeat: int = cfg.env_frameskip // eval_env_frameskip
cfg.env_frameskip = cfg.eval_env_frameskip = eval_env_frameskip

cfg.num_envs = 1
env = make_env_func_batched(
    cfg,
    env_config=AttrDict(worker_index=0, vector_index=0, env_id=0),
    render_mode=None,
)
env_info = extract_env_info(env, cfg)

if hasattr(env.unwrapped, "reset_on_init"):
  env.unwrapped.reset_on_init = False

actor_critic = create_actor_critic(cfg, env.observation_space, env.action_space)
actor_critic.eval()

device = torch.device("cpu" if cfg.device == "cpu" else "cuda")
actor_critic.model_to_device(device)

# Register activation hooks
layers_to_log = [
    "encoder.DG_projection.linear",
    "core",
    "decoder.mlp.1",
    "decoder.mlp.3",
]
act_buffers = collections.defaultdict(list)


def make_hook(layer_name):

  def _hook(_m, _inp, out):
    if isinstance(out, (tuple, list)):
      out = out[0]
    act_buffers[layer_name].append(out.detach().cpu())

  return _hook


# hook the listed layers that exist, plus every Linear layer inside the decoder (whatever it is called)
modules = dict(actor_critic.named_modules())
log.info("Decoder modules: %s", [n for n in modules if "decoder" in n])
for name, mod in modules.items():
  if "decoder" in name and isinstance(mod, torch.nn.Linear) and name not in layers_to_log:
    layers_to_log.append(name)
for layer_to_log in layers_to_log:
  if layer_to_log not in modules:
    log.warning(f"Layer '{layer_to_log}' not found; skipping hook.")
    continue
  try:
    modules[layer_to_log].register_forward_hook(make_hook(layer_to_log))
    log.info(f"Hooked layer '{layer_to_log}'.")
  except RuntimeError as e:          # compiled (jit) modules do not accept hooks
    log.warning(f"Layer '{layer_to_log}' cannot be hooked ({e}); skipping.")

policy_id = cfg.policy_index
name_prefix = dict(latest="checkpoint", best="best")[cfg.load_checkpoint_kind]
checkpoints = BaseLearner.get_checkpoints(
    BaseLearner.checkpoint_dir(cfg, policy_id), f"{name_prefix}_*"
)
checkpoint_dict = BaseLearner.load_checkpoint(checkpoints, device)
actor_critic.load_state_dict(checkpoint_dict["model"])

obs, infos = env.reset()
rnn_states = torch.zeros(
    [env.num_agents, get_rnn_size(cfg)], dtype=torch.float32, device=device
)
episode_reward = None
finished_episode = [False for _ in range(env.num_agents)]
num_frames = 0
num_traj = 0
pose_records = []


def max_frames_reached(frames):
  return cfg.max_num_frames is not None and frames > cfg.max_num_frames


with torch.no_grad():
  while not max_frames_reached(num_frames):
    normalized_obs = prepare_and_normalize_obs(actor_critic, obs)
    policy_outputs = actor_critic(normalized_obs, rnn_states)

    hl_K = getattr(cfg, "hl_K", getattr(actor_critic.cfg, "hl_K", 2))
    if "hl_z" in policy_outputs:
      hl_z_tensor = policy_outputs["hl_z"]
    else:
      hl_z_tensor = policy_outputs["new_rnn_states"][:, -hl_K:]

    hl_modes = hl_z_tensor.argmax(dim=-1).cpu().numpy()
    actions = policy_outputs["actions"]

    if cfg.eval_deterministic:
      actions = argmax_actions(actor_critic.action_distribution())

    if actions.ndim == 1:
      actions = unsqueeze_tensor(actions, dim=-1)
    actions = preprocess_actions(env_info, actions)

    rnn_states = policy_outputs["new_rnn_states"]

    for _ in range(render_action_repeat):
      obs, rew, terminated, truncated, infos = env.step(actions)
      frame_idx = num_frames
      pos = obs["DEBUG.POS.TRANS"]
      rot = obs["DEBUG.POS.ROT"]

      current_context = (
          int(obs["INSTR"][0].item()) if "INSTR" in obs else 0
      )

      for agent_i in range(env.num_agents):
        agent_mode = int(hl_modes[agent_i])
        pose_records.append({
            "frame": frame_idx,
            "agent": agent_i,
            "x": float(pos[agent_i, 0]),
            "y": float(pos[agent_i, 1]),
            "z": float(pos[agent_i, 2]),
            "rot_x": float(rot[agent_i, 0]),
            "rot_y": float(rot[agent_i, 1]),
            "rot_z": float(rot[agent_i, 2]),
            "num_traj": num_traj,
            "context": current_context,
            "hl_mode": agent_mode,
            "mode_1based": agent_mode + 1,
            "info": json.dumps(infos[agent_i], default=str),
            "reward": float(rew[agent_i].item()),
            "highrew_hit": bool(infos[agent_i].get("highrew_hit", False)),
            "chosen_arm": int(infos[agent_i].get("chosen_arm", -1)),
        })

      dones = make_dones(terminated, truncated).cpu().numpy()
      num_frames += 1
      if num_frames % 5000 == 0:
        log.info(f"Progress: {num_frames} / {max_frames} frames...")

      for agent_i, done_flag in enumerate(dones):
        if done_flag:
          num_traj += 1

env.close()

# ---------------------------------------------------------------------------
# 5. Save Outputs to BOTH Locations
# ---------------------------------------------------------------------------
ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

# Location 1: Original train_dir experiment folder
orig_dir = pathlib.Path(experiment_dir(cfg=cfg))
telemetry_dir_1 = orig_dir / "telemetry"
telemetry_dir_1.mkdir(parents=True, exist_ok=True)

# Location 2: Master destination folder under HL_RNN_raw/shiftregister
telemetry_dir_2 = (pathlib.Path(args.output_dir) if args.output_dir
                   else pathlib.Path("<the path that is there now>")) / expname
telemetry_dir_2.mkdir(parents=True, exist_ok=True)

# Save Pose CSV to Location 1
csv_path_1 = telemetry_dir_1 / f"pose_{ts}.csv"
pddata = pd.DataFrame(pose_records)
pddata.to_csv(csv_path_1, index=False)
log.info("Saved %d pose rows to %s", len(pose_records), csv_path_1)

# Copy Pose CSV to Location 2
csv_path_2 = telemetry_dir_2 / f"pose_{ts}.csv"
shutil.copy2(csv_path_1, csv_path_2)

# Save Activations HDF5 to Location 1 & Copy to Location 2
act_path_1 = telemetry_dir_1 / f"activations_{ts}.h5"
with h5py.File(act_path_1, "w") as h5:
  for layer, lst in act_buffers.items():
    if lst:
      data = torch.cat(lst, dim=0).numpy()
      h5.create_dataset(layer, data=data, compression="gzip")
shutil.copy2(act_path_1, telemetry_dir_2 / f"activations_{ts}.h5")

# ---------------------------------------------------------------------------
# 6. Auto-Extract Completed Trials (Saved ONLY to outputs folder) (same as in analyze_choice_seqs.py)
# ---------------------------------------------------------------------------
trials = []
trial_counter = 0
BLOCK_SIZE = 15

for r in pose_records:
  info_str = r.get("info", "")
  if "{" not in info_str:
    continue
  try:
    inf = json.loads(info_str)
  except:
    continue

  hi_hit = bool(inf.get("highrew_hit", False))
  hi_miss = bool(inf.get("highrew_miss", False))
  lo_hit = bool(inf.get("lowrew_hit", False))
  lo_miss = bool(inf.get("lowrew_miss", False))

  if hi_hit or hi_miss or lo_hit or lo_miss:
    trial_counter += 1
    trials.append({
        "trial_idx": trial_counter,
        "frame": r["frame"],
        "context": r["context"],
        "chose_high_arm": int(hi_hit or hi_miss),
        "rewarded": int(hi_hit or lo_hit),
        "block": ((trial_counter - 1) // BLOCK_SIZE) + 1,
        "trial_in_block": ((trial_counter - 1) % BLOCK_SIZE) + 1,
        "hl_mode": r["hl_mode"],
        "chosen_arm": r["chosen_arm"],
    })

trial_df = pd.DataFrame(trials)
if not trial_df.empty:
  output_csv_path = telemetry_dir_2 / "trial_by_trial_choices.csv"
  trial_df.to_csv(output_csv_path, index=False)
  log.info(
      f"Extracted and saved {len(trial_df)} trials"
      f" ({len(trial_df)//BLOCK_SIZE} blocks) ONLY to {output_csv_path}"
  )

log.info("Telemetry Complete!")