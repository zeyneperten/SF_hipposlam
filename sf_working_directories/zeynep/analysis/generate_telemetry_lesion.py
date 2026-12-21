"""Lesion test: stage-end telemetry with chosen DG units set to 0 (causal test of the DG).

Identical to generate_telemetry_stageend.py (register emptied at every episode start, policy 0, latest checkpoint,
explicit environment), plus:
  --lesion_units 3,7      units that are set to 0 in every forward pass ("" = no lesion)
  --lesion_layer           dg (default): the 16 DG features, at the output of encoder DG_projection. The mode gate
                           multiplies this output afterwards, so a lesioned feature reaches CA3 as 0 in both modes.
                           decoder.layer1 / decoder.layer3: units of the decoder (counted from 1 in decoder.mlp).
Instead of --lesion_units, the units can be chosen from the intact stage-end telemetry of the same run:
  --select top      the --k DG features with the highest mean activity (gated output, as CA3 receives it)
  --select random   --k features drawn from the other active features, seeded by the run's seed
  --select rank     only the k-th most active feature (k = 1 is the most active one)
  --select half     the most active half of the active features (n/2 rounded up: 3 -> 2, 5 -> 3, 8 -> 4)
  --select all      every active feature
A feature counts as active if its mean is at least ACTIVE_FRAC (1 %) of the run's largest mean; features below that
are effectively silent (means of 1e-14 and less occur). The job stops if the selection cannot be made (k larger than
the number of active features, or too few others for the random control), so it never runs unlesioned by mistake.
  --intact_dir DIR  folder that holds <exp_name>/activations_*.h5 of the intact run (newest file is used)
The lesion is applied before the activations are recorded. For the DG, the script checks that the lesioned
features are 0 in the recorded core output (DG features = core[:, :16*71:71]).
The intact condition is the stage-end telemetry of the same run.

--- Description of generate_telemetry_stageend.py ---
Telemetry for the stage-end checkpoints of the curricula (pre-training stages and full task).

Same rollout and output as generate_telemetry_decoder.py, with three changes:
  1. The HL register (the recurrent state) is emptied at the start of every episode, as in training.
     The older telemetry scripts carried it over from the previous episode.
  2. Policy 0 is always used (--policy_index, default 0), and the latest checkpoint of that policy,
     which is the end of the stage (milestones/ is not searched).
  3. The environment is given explicitly (--eval_env), so a pre-training checkpoint can be run both
     on its own stage and on the full task (ymaze_80).

Saves, for every policy step:
  pose_<ts>.csv         x, y, context, hl_mode, chosen_arm, reward, info, num_traj (episode), ...
  activations_<ts>.h5   core (DG features = core[:, :16*71:71]), decoder.layer1, decoder.layer3
  meta_<ts>.json        checkpoint, policy, environments, number of episodes and register resets

Files go ONLY to <output_dir>/<exp_name>/ (nothing is written to the training folder).

Usage (on the cluster, through run_telemetry_stageend.sh):
  python -m sf_working_directories.zeynep.analysis.generate_telemetry_stageend \
      --exp_name RUN --train_dir DIR --eval_env ymaze_80 --output_dir OUT
"""
import argparse
import collections
import datetime
import json
import pathlib

import h5py
import numpy as np
import pandas as pd
import torch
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
from sample_factory.utils.utils import log
from sf_working_directories.zeynep.dmlab.train_hipposlam import (
    parse_dmlab_args,
    register_dmlab_components,
)

# ---------------------------------------------------------------------------
# 1. Arguments
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--exp_name", type=str, required=True)
parser.add_argument("--train_dir", type=str, required=True)
parser.add_argument("--eval_env", type=str, required=True,
                    help="Environment to run in, e.g. the stage's own env or ymaze_80 (full task)")
parser.add_argument("--policy_index", type=int, default=0)
parser.add_argument("--max_num_frames", type=int, default=150000)
parser.add_argument("--output_dir", type=str, required=True,
                    help="Save folder; the run name is appended")
parser.add_argument("--decoder_layers", type=str, default="1,3",
                    help="Positions inside decoder.mlp, counted from 1")
parser.add_argument("--lesion_units", type=str, default="",
                    help="Comma-separated unit indices of --lesion_layer to set to 0")
parser.add_argument("--lesion_layer", type=str, default="dg")
parser.add_argument("--select", choices=("top", "random", "rank", "half", "all"), default=None)
parser.add_argument("--k", type=int, default=4)
parser.add_argument("--intact_dir", type=str, default=None)
parser.add_argument("--no_register_reset", action="store_true",
                    help="Carry the register over episode ends, like the older telemetry (for comparison only)")
args, _ = parser.parse_known_args()

expname = args.exp_name
max_frames = str(args.max_num_frames)
dec_positions = [int(s) for s in args.decoder_layers.split(",") if s.strip()]
reset_register = not args.no_register_reset
lesion_units = [int(s) for s in args.lesion_units.split(",") if s.strip()]
selection = None
if args.select:
  import re as _re
  if lesion_units or args.lesion_layer != "dg" or not args.intact_dir:
    raise RuntimeError("--select needs --lesion_layer dg, --intact_dir and no --lesion_units")
  files = sorted((pathlib.Path(args.intact_dir) / expname).glob("activations_*.h5"))
  if not files:
    raise RuntimeError(f"no intact telemetry in {args.intact_dir}/{expname}")
  with h5py.File(files[-1], "r") as h5:
    core_ds = h5["core"]
    n_dg = 16
    dg_intact = np.asarray(core_ds[:, : n_dg * 71 : 71], dtype=np.float64)
  means = dg_intact.mean(0)
  ACTIVE_FRAC = 0.01
  active = [int(i) for i in np.argsort(-means) if means[i] >= ACTIVE_FRAC * means.max() and means[i] > 0]
  n_act = len(active)
  if args.select in ("top", "rank") and not 1 <= args.k <= n_act:
    raise RuntimeError(f"--select {args.select} --k {args.k}: this run has {n_act} active DG features {active}")
  top = active[: args.k] if args.select in ("top", "random") else []
  if args.select == "top":
    lesion_units = sorted(top)
  elif args.select == "rank":
    lesion_units = [active[args.k - 1]]
  elif args.select == "half":
    lesion_units = sorted(active[: (n_act + 1) // 2])
  elif args.select == "all":
    lesion_units = sorted(active)
  else:
    rest = active[args.k:]
    if len(rest) < args.k:
      raise RuntimeError(f"--select random --k {args.k}: only {len(rest)} other active DG features {rest} "
                         f"besides the top {args.k} {top}")
    seed_m = _re.search(r"_see_(\d+)", expname)
    rng = np.random.default_rng(int(seed_m.group(1)) if seed_m else 0)
    lesion_units = sorted(int(i) for i in rng.choice(rest, size=args.k, replace=False))
  if not lesion_units:
    raise RuntimeError("selection gave no units")
  selection = {"select": args.select, "k": args.k, "intact_file": str(files[-1]),
               "dg_mean_activity": [float(m) for m in means], "active_frac": ACTIVE_FRAC,
               "active_by_rank": active, "active_units": n_act, "top_units": sorted(top)}

log.info("=" * 60)
log.info("Lesion telemetry")
log.info(f"  lesion:         {args.lesion_layer} units {lesion_units}"
         + (f" ({args.select} {args.k}, chosen from {selection['intact_file']})" if selection else ""))
log.info(f"  Exp:            {expname}")
log.info(f"  Train dir:      {args.train_dir}")
log.info(f"  eval env:       {args.eval_env}")
log.info(f"  policy:         {args.policy_index}")
log.info(f"  register reset: {reset_register}")
log.info(f"  max_frames:     {max_frames}")
log.info(f"  decoder layers: {dec_positions} (counted from 1 in decoder.mlp)")
log.info(f"  output:         {args.output_dir}/{expname}")
log.info("=" * 60)

# The env the run was trained on, before it is overridden
run_cfg_path = pathlib.Path(args.train_dir) / expname / "config.json"
train_env = json.loads(run_cfg_path.read_text()).get("env")
log.info(f"  trained on:     {train_env}")

# ---------------------------------------------------------------------------
# 2. Config, env, model (same settings as generate_telemetry_decoder)
#    core_name, rnn_size, d_H and history_len come from the run's config.json
# ---------------------------------------------------------------------------
cli = [
    "--algo", "APPO",
    "--env", args.eval_env,
    "--experiment", expname,
    "--train_dir", args.train_dir,
    "--max_num_frames", max_frames,
    "--num_envs", "8",
    "--dmlab_level_cache_path", "./.dmlab_cache",
    "--load_checkpoint_kind", "latest",
    "--policy_index", str(args.policy_index),
    "--use_jit", "False",
    "--with_pos_obs", "True",
    "--no_render",
    "--oracle_context", "False",
    "--DG_context_mod", "None",
    "--Decoder_context_mod", "enter",
    "--hl_DG_mod", "sigmoid",
    "--core_name", "BypassSS_HighLevelRNN",
    "--reward_scale", "0.1",
    "--learning_rate", "0.00002",
    "--hl_K", "2",
    "--hl_dg_from_prev_z", "True",
]
# Only these override config.json (everything else is read from the checkpoint run)
cli_dict = {
    "algo": "APPO",
    "env": args.eval_env,
    "experiment": expname,
    "train_dir": args.train_dir,
    "max_num_frames": max_frames,
    "num_envs": "8",
    "dmlab_level_cache_path": "./.dmlab_cache",
    "load_checkpoint_kind": "latest",
    "policy_index": args.policy_index,
    "no_render": True,
    "use_jit": False,          # hooks do not work on jit-compiled modules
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
         f"d_H={cfg.hl_d_H}, history_len={cfg.hl_history_len}, env={cfg.env}, "
         f"policy_index={cfg.policy_index}, use_jit={cfg.use_jit}")
if cfg.env != args.eval_env:
  raise RuntimeError(f"env is {cfg.env} after loading the config, expected {args.eval_env}")
if selection and cfg.Hippo_n_feature != 16:
  raise RuntimeError(f"unit selection assumed 16 DG features, the run has {cfg.Hippo_n_feature}")
if cfg.policy_index != args.policy_index:
  raise RuntimeError(f"policy_index is {cfg.policy_index}, expected {args.policy_index}")

eval_env_frameskip = cfg.env_frameskip
render_action_repeat = cfg.env_frameskip // eval_env_frameskip
cfg.env_frameskip = cfg.eval_env_frameskip = eval_env_frameskip

cfg.num_envs = 1
env = make_env_func_batched(
    cfg, env_config=AttrDict(worker_index=0, vector_index=0, env_id=0), render_mode=None
)
env_info = extract_env_info(env, cfg)
if hasattr(env.unwrapped, "reset_on_init"):
  env.unwrapped.reset_on_init = False

actor_critic = create_actor_critic(cfg, env.observation_space, env.action_space)
actor_critic.eval()
device = torch.device("cpu" if cfg.device == "cpu" else "cuda")
actor_critic.model_to_device(device)

# ---------------------------------------------------------------------------
# 3. Hooks
# ---------------------------------------------------------------------------
modules = dict(actor_critic.named_modules())
log.info("Decoder modules: %s", [n for n in modules if "decoder" in n])

dec_mlp = getattr(getattr(actor_critic, "decoder", None), "mlp", None)
if dec_mlp is None:
  cands = [m for n, m in modules.items() if n.endswith("decoder.mlp")]
  if not cands:
    raise RuntimeError("No decoder.mlp found in the model; see 'Decoder modules' above.")
  dec_mlp = cands[0]
dec_children = list(dec_mlp.children())
log.info("decoder.mlp: %s", [f"{i + 1}: {c}" for i, c in enumerate(dec_children)])

to_hook = {"core": modules.get("core")}
for p in dec_positions:
  if not 1 <= p <= len(dec_children):
    raise RuntimeError(f"decoder layer {p} does not exist: decoder.mlp has "
                       f"{len(dec_children)} layers (counted from 1).")
  to_hook[f"decoder.layer{p}"] = dec_children[p - 1]

act_buffers = collections.defaultdict(list)
n_calls = collections.Counter()


def make_hook(name):
  def _hook(_m, _inp, out):
    if isinstance(out, (tuple, list)):
      out = out[0]
    act_buffers[name].append(out.detach().cpu().float())
    n_calls[name] += 1
  return _hook


# The lesion hook is registered first, so the recording hook below sees the lesioned output.
n_lesion_calls = collections.Counter()
if lesion_units:
  if args.lesion_layer == "dg":
    cands = [(n, m) for n, m in modules.items() if n.endswith("DG_projection")]
    if len(cands) != 1:
      raise RuntimeError(f"expected one DG_projection module, found {[n for n, _ in cands]}")
    log.info(f"DG module: {cands[0][0]}: {cands[0][1]}")
    lesion_mod = cands[0][1]
  elif args.lesion_layer.startswith("decoder.layer"):
    lp = int(args.lesion_layer.replace("decoder.layer", ""))
    if not 1 <= lp <= len(dec_children):
      raise RuntimeError(f"{args.lesion_layer} does not exist: decoder.mlp has {len(dec_children)} layers")
    lesion_mod = dec_children[lp - 1]
  else:
    raise RuntimeError(f"--lesion_layer must be dg or decoder.layerN, got {args.lesion_layer}")
  n_units = getattr(lesion_mod, "out_features", None)
  if n_units is None or max(lesion_units) >= n_units or min(lesion_units) < 0 or len(set(lesion_units)) != len(lesion_units):
    raise RuntimeError(f"lesion units {lesion_units} do not fit {args.lesion_layer} ({lesion_mod})")
  lesion_idx = torch.tensor(lesion_units, dtype=torch.long)

  def _lesion(_m, _inp, out):
    out = out.clone()
    out[..., lesion_idx] = 0.0
    n_lesion_calls["calls"] += 1
    return out

  lesion_mod.register_forward_hook(_lesion)
  log.info(f"Lesion: {len(lesion_units)} of {n_units} units of {args.lesion_layer} set to 0: {lesion_units}")

for name, mod in to_hook.items():
  if mod is None:
    raise RuntimeError(f"Layer '{name}' not found in the model.")
  mod.register_forward_hook(make_hook(name))
  log.info(f"Hooked '{name}': {mod.__class__.__name__}")

# ---------------------------------------------------------------------------
# 4. Load the latest checkpoint of the policy (= end of the stage)
# ---------------------------------------------------------------------------
ckpt_dir = BaseLearner.checkpoint_dir(cfg, args.policy_index)
checkpoints = BaseLearner.get_checkpoints(ckpt_dir, "checkpoint_*")
if not checkpoints:
  raise RuntimeError(f"No checkpoint in {ckpt_dir}")
checkpoint_dict = BaseLearner.load_checkpoint(checkpoints, device)
actor_critic.load_state_dict(checkpoint_dict["model"])
ckpt_name = pathlib.Path(checkpoints[-1]).name
ckpt_frames = int(pathlib.Path(checkpoints[-1]).stem.split("_")[-1])
log.info(f"Checkpoint: {checkpoints[-1]} ({ckpt_frames / 1e6:.1f}M frames)")

# ---------------------------------------------------------------------------
# 5. Rollout; the register is emptied when an episode ends
# ---------------------------------------------------------------------------
obs, infos = env.reset()
rnn_states = torch.zeros([env.num_agents, get_rnn_size(cfg)], dtype=torch.float32, device=device)
num_frames = 0
num_traj = 0
n_resets = 0
n_forward = 0
pose_records = []
hl_K = getattr(cfg, "hl_K", 2)

with torch.no_grad():
  while num_frames <= cfg.max_num_frames:
    calls_before = dict(n_calls)
    normalized_obs = prepare_and_normalize_obs(actor_critic, obs)
    policy_outputs = actor_critic(normalized_obs, rnn_states)
    n_forward += 1
    for name in to_hook:
      if n_calls[name] - calls_before.get(name, 0) != 1:
        raise RuntimeError(f"Layer '{name}' fired {n_calls[name] - calls_before.get(name, 0)} "
                           f"times in one step; rows would not match frames.")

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
    rnn_states = policy_outputs["new_rnn_states"].clone()

    for _ in range(render_action_repeat):
      obs, rew, terminated, truncated, infos = env.step(actions)
      pos = obs["DEBUG.POS.TRANS"]
      rot = obs["DEBUG.POS.ROT"]
      current_context = int(obs["INSTR"][0].item()) if "INSTR" in obs else 0

      for agent_i in range(env.num_agents):
        agent_mode = int(hl_modes[agent_i])
        pose_records.append({
            "frame": num_frames,
            "step": n_forward - 1,          # row index in the .h5 activations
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
        log.info(f"Progress: {num_frames} / {max_frames} frames, {num_traj} episodes done")
      for agent_i, done_flag in enumerate(dones):
        if done_flag:
          num_traj += 1
          if reset_register:       # as in training: the next episode starts with an empty register
            rnn_states[agent_i].zero_()
            n_resets += 1

env.close()
log.info(f"{num_traj} episodes ended, register emptied {n_resets} times")
if lesion_units and n_lesion_calls["calls"] != n_forward:
  raise RuntimeError(f"lesion hook ran {n_lesion_calls['calls']} times in {n_forward} forward passes")


# ---------------------------------------------------------------------------
# 6. Check and save
# ---------------------------------------------------------------------------
out_dir = pathlib.Path(args.output_dir) / expname
out_dir.mkdir(parents=True, exist_ok=True)
ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

arrays = {}
for name in to_hook:
  data = torch.cat(act_buffers[name], dim=0).numpy().astype(np.float32)
  if data.shape[0] != n_forward * env.num_agents:
    raise RuntimeError(f"'{name}' has {data.shape[0]} rows, expected "
                       f"{n_forward * env.num_agents} (one per step and agent).")
  arrays[name] = data
  log.info(f"  {name:32s} shape {data.shape}")
if lesion_units and args.lesion_layer in arrays and np.abs(arrays[args.lesion_layer][:, lesion_units]).max() != 0:
  raise RuntimeError("lesioned units are not 0 in the recorded layer")
if lesion_units and args.lesion_layer == "dg":
  n_dg = cfg.Hippo_n_feature
  dg_rec = arrays["core"][:, : n_dg * 71 : 71]
  if dg_rec.shape[1] != n_dg:
    raise RuntimeError(f"recorded DG has {dg_rec.shape[1]} columns, expected {n_dg}")
  if np.abs(dg_rec[:, lesion_units]).max() != 0:
    raise RuntimeError("lesioned DG features are not 0 in the recorded core output")
  log.info(f"Check: lesioned DG features are 0 in all {dg_rec.shape[0]} recorded steps; "
           f"other features active in {100 * (dg_rec > 0).mean():.1f}% of entries")

pose_path = out_dir / f"pose_{ts}.csv"
pd.DataFrame(pose_records).to_csv(pose_path, index=False)
log.info("Saved %d pose rows to %s", len(pose_records), pose_path)

act_path = out_dir / f"activations_{ts}.h5"
with h5py.File(act_path, "w") as h5:
  for name, data in arrays.items():
    ds = h5.create_dataset(name, data=data, compression="gzip")
    if name.startswith("decoder.layer"):
      p = int(name.replace("decoder.layer", ""))
      ds.attrs["module"] = str(dec_children[p - 1])
      ds.attrs["position_in_decoder_mlp_from_1"] = p
  h5.attrs["exp_name"] = expname
  h5.attrs["n_steps"] = n_forward
  h5.attrs["num_agents"] = env.num_agents
  h5.attrs["rows"] = "one row per policy step; pose_*.csv column 'step' gives the row"
log.info("Saved activations to %s", act_path)

meta = {
    "exp_name": expname,
    "train_dir": args.train_dir,
    "trained_on": train_env,
    "eval_env": args.eval_env,
    "policy_index": args.policy_index,
    "checkpoint": ckpt_name,
    "checkpoint_frames": ckpt_frames,
    "register_reset_at_episode_start": reset_register,
    "episodes_ended": num_traj,
    "register_resets": n_resets,
    "policy_steps": n_forward,
    "lesion_layer": args.lesion_layer if lesion_units else None,
    "lesion_units": lesion_units,
    "selection": selection,
}
(out_dir / f"meta_{ts}.json").write_text(json.dumps(meta, indent=2))
log.info("Lesion telemetry complete!")
