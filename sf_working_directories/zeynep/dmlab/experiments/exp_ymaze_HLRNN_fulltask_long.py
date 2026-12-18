"""Full task, continued from the LONG stage-1 pretrainings (330M frames, folders _long).

Launched by launch_fulltask_long.sh with SR_RUN=2step (80Rew_detSwitch and 100Rew_probSwitch) or SR_RUN=det (100_alt2).
Same settings as the original full-task runs; only the starting checkpoints are different.

- A seed is launched only if policy 0 of its _long run has reached MIN_M million frames (330). Others are listed as
  NOT READY and skipped. Run the same command again later: it launches only the seeds that were not launched before.
- On submit, the starting checkpoint (and its config.json) is copied to <new folder>/handover/. The job starts from
  this copy, so a stage-1 run that is still training cannot delete it while the job waits in the queue.
- Before anything is launched, the settings are compared with an original full-task run (_newpbt).
- The new runs are called 2steplong_... so they are never mixed up with the original 2step_... runs.
"""
import json
import os
import shutil
from pathlib import Path

from sample_factory.launcher.run_description import Experiment, ParamGrid, RunDescription

# -------------------------------------------------------------------------------------------------
# 1. Settings
# -------------------------------------------------------------------------------------------------
SR = Path('/work/classic/fr_ze12-data2/ymaze_HLRNN/transfer/SR_curriculum')
SIZE = '64_60mb'
ENV_FULL = 'ymaze_80'                    # full task
TRAIN_FOR_FRAMES = 160_000_000           # full-task stage, same as the original runs (counter restarts at 0)
MIN_M = float(os.environ.get('MIN_M', 330))   # policy 0 must have at least this many million frames
SOURCE_POLICY = 0
SEEDS = [0, 1111, 2222, 3333, 4444, 5555, 6666, 7777, 8888, 9999]
SUBMIT = os.environ.get('SR_SUBMIT') == '1'

# name of the new runs, stage-1 folder, env of the stage-1 run
LAUNCHES = {
    '2step': ('2step_stage2', [
        (f'2steplong_stage2_from80Rew_detSwitch_{SIZE}', '2step_stage1', 'ymaze_80Rew_detSwitch'),
        (f'2steplong_stage2_from100Rew_probSwitch_{SIZE}', '2step_stage1', 'ymaze_100Rew_probSwitch'),
    ]),
    'det': ('2step_stage2_fromDet', [
        (f'2steplong_stage2_fromDet_{SIZE}', '3step_stage1', 'ymaze_100_alt2'),
    ]),
}
which = os.environ.get('SR_RUN')
if which not in LAUNCHES:
    raise SystemExit(f'Set SR_RUN to one of {list(LAUNCHES)} (got {which!r}).')
TARGET, RUNS = LAUNCHES[which]
NEW_DIR = SR / f'{TARGET}_{SIZE}' / '_long'          # the new full-task runs
OLD_DIR = SR / f'{TARGET}_{SIZE}' / '_newpbt'        # the original full-task runs (only read, for the comparison)

# -------------------------------------------------------------------------------------------------
# 2. Settings of the full task (copied from exp_ymaze_SR_curriculum_next_newpbt.py)
# -------------------------------------------------------------------------------------------------
COMMON_CLI = (
    f'--train_for_env_steps={TRAIN_FOR_FRAMES} '
    '--wandb_project=ymaze_HighLevelRNN_NEW_curriculum_SR '
    '--algo=APPO '
    '--gamma=0.995 '
    '--gae_lambda=0.975 '
    '--use_rnn=True '
    '--num_workers=8 '
    '--num_envs_per_worker=4 '
    '--worker_num_splits=4 '
    '--num_epochs=1 '
    '--rollout=64 '
    '--recurrence=64 '
    '--batch_size=2048 '
    '--num_batches_per_epoch=2 '
    '--benchmark=False '
    '--max_grad_norm=0.0 '
    '--dmlab_renderer=software '
    '--decorrelate_experience_max_seconds=120 '
    '--nonlinearity=relu '
    '--rnn_type=gru '
    '--dmlab_extended_action_set=False '
    '--encoder_conv_architecture=layer2_resnet18 '
    '--encoder_conv_mlp_layers=256 '
    '--dmlab_one_task_per_worker=True '
    '--set_workers_cpu_affinity=False '
    '--dmlab_use_level_cache=True '
    '--num_policies=4 '
    '--pbt_replace_reward_gap=0.01 '
    '--pbt_replace_reward_gap_absolute=0.15 '
    '--pbt_period_env_steps=2000000 '
    '--pbt_start_mutation=10000000 '
    '--with_pbt=True '
    '--max_policy_lag=35 '
    '--use_record_episode_statistics=True '
    '--keep_checkpoints=10 '
    '--save_every_sec=120 '
    '--save_milestones_sec=5400 '
    '--decoder_mlp_layers 64 64 '
    '--env_frameskip=4 '
    '--dmlab_navigation_action_set=True '
    '--core_name=BypassSS_HighLevelShiftRegister '
    '--DG_name=batchnorm_relu '
    '--learning_rate=0.0002 '
    '--fix_encoder_when_load=True '
    '--with_wandb=True '
    '--wandb_user=xiaoxionglin-bernstein-center-freiburg '
    '--pbt_mix_policies_in_one_env=False '
    '--pbt_target_objective=lenweighted_correct_arm '
    '--with_number_instruction=True '
    '--save_best_metric=lenweighted_correct_arm '
    '--device=cpu '
    '--Hippo_n_feature=16 '
    '--number_instruction_coef=200 '
    '--DG_BN_intercept=2.43 '
    '--depth_sensor=True '
    '--normalize_input=False '
    '--Hippo_L=64 '
    '--Hippo_R=8 '
    '--rnn_size=1328 '
    '--save_best_every_sec=30 '
    '--reward_input=False '
    '--DG_context_mod=None '
    '--oracle_context=False '
    '--Decoder_context_mod=enter '
    '--hl_K=2 '
    '--hl_is_policy=True '
    '--reward_scale=0.1 '
    '--hl_DG_mod=sigmoid '
    '--oracle_freeze_controller=False '
    '--hl_dg_from_prev_z=True '
)


# -------------------------------------------------------------------------------------------------
# 3. Check: same settings as an original full-task run?
# -------------------------------------------------------------------------------------------------
def check_settings():
    cfgs = [p for p in sorted((OLD_DIR / 'train_dir').glob('**/config.json')) if '_see_' in p.parent.name]
    if not cfgs:
        raise SystemExit(f'STOP: no original full-task run found in {OLD_DIR}/train_dir')
    old = json.loads(cfgs[0].read_text())
    tokens = (f'--env={ENV_FULL} ' + COMMON_CLI).split()
    new = {}
    for tok in tokens:
        if tok.startswith('--'):
            key, _, val = tok[2:].partition('=')
            new[key] = [val] if val else []
        else:                                        # e.g. --decoder_mlp_layers 64 64
            new[key].append(tok)
    diff = []
    for key, val in new.items():
        o = old.get(key, '(not there)')
        o = [str(x) for x in o] if isinstance(o, list) else [str(o)]
        same = o == val
        if not same and len(o) == len(val) == 1:
            try:
                same = float(o[0]) == float(val[0])
            except ValueError:
                pass
        if not same:
            diff.append(f'{key}: original {" ".join(o)}, here {" ".join(val)}')
    print(f'Settings compared with {cfgs[0].parent.name}: ' + ('all the same' if not diff else 'DIFFERENT'))
    if diff:
        raise SystemExit('STOP, nothing launched. Settings that differ from the original run:\n  ' + '\n  '.join(diff))


# -------------------------------------------------------------------------------------------------
# 4. Find the newest policy-0 checkpoint of each seed
# -------------------------------------------------------------------------------------------------
def find_source(folder, env, seed):
    root = SR / f'{folder}_{SIZE}' / '_long' / 'train_dir'
    runs = [d.parent for d in root.glob(f'**/checkpoint_p{SOURCE_POLICY}')
            if f'env_{env}_see_{seed}_' in d.parent.name]
    if len(runs) != 1:
        raise SystemExit(f'STOP: expected 1 run for {env}, seed {seed} in {root}, found {[r.name for r in runs]}')
    run = runs[0]
    cfg = json.loads((run / 'config.json').read_text())
    if (cfg.get('env'), cfg.get('hl_d_H'), cfg.get('hl_history_len')) != (env, 64, 60):
        raise SystemExit(f'STOP: unexpected env / d_H / history in {run}/config.json')
    files = list((run / f'checkpoint_p{SOURCE_POLICY}').glob('checkpoint_*.pth'))
    if not files:
        raise SystemExit(f'STOP: no checkpoint in {run}/checkpoint_p{SOURCE_POLICY}')
    newest = max(files, key=lambda p: int(p.stem.split('_')[-1]))
    return run, newest, int(newest.stem.split('_')[-1])


def hand_over(run, ckpt, dest):
    """Copy the checkpoint and its config.json; the copy has the folder layout that hl_transfer expects."""
    (dest / ckpt.parent.name).mkdir(parents=True)
    shutil.copy2(run / 'config.json', dest / 'config.json')
    return str(shutil.copy2(ckpt, dest / ckpt.parent.name / ckpt.name))


# -------------------------------------------------------------------------------------------------
# 5. Build the jobs
# -------------------------------------------------------------------------------------------------
check_settings()
ready, n_wait, n_done = [], 0, 0
for name, folder, env in RUNS:
    print(f'\n{name}: {env} (_long) -> {ENV_FULL}')
    for seed in SEEDS:
        run, ckpt, frames = find_source(folder, env, seed)
        dest = NEW_DIR / 'handover' / name / run.name
        if dest.exists():
            n_done += 1
            print(f'    seed {seed:>4}: already launched, skipped')
        elif frames < MIN_M * 1e6:
            n_wait += 1
            print(f'    seed {seed:>4}: NOT READY, policy 0 at {frames / 1e6:.1f}M of {MIN_M:.0f}M, skipped')
        else:
            ready.append((name, seed, run, ckpt, dest))
            print(f'    seed {seed:>4}: ready, policy 0 at {frames / 1e6:.1f}M')
print(f'\n{which}: {len(ready)} to launch, {n_wait} not ready, {n_done} already launched\n')
if not ready:
    raise SystemExit(0)

_experiments = []
for name, _, _ in RUNS:
    pairs = [[seed, hand_over(run, ckpt, dest) if SUBMIT else str(ckpt)]
             for n, seed, run, ckpt, dest in ready if n == name]
    if pairs:
        grid = ParamGrid([(('seed', 'hl_transfer_checkpoint'), pairs)])
        _experiments.append(Experiment(name, f'--env={ENV_FULL} ' + COMMON_CLI, list(grid.generate_params(False))))

RUN_DESCRIPTION = RunDescription('SR_next', experiments=_experiments)
