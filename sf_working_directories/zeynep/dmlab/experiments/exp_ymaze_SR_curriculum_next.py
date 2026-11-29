"""Next curriculum stage: every seed continues from the latest checkpoint of its own previous-stage run.

Choose what to launch with SR_RUN on the command line (see the end of this file).
Each stage trains for TRAIN_FOR_FRAMES frames per policy; the step counter restarts at 0 in every stage.
"""
import os
from pathlib import Path

from sample_factory.launcher.run_description import Experiment, ParamGrid, RunDescription

# -------------------------------------------------------------------------------------------------
# 1. Settings
# -------------------------------------------------------------------------------------------------
SR = Path('/work/classic/fr_ze12-data2/ymaze_HLRNN/transfer/SR_curriculum')

ENV_FULL = 'ymaze_80'                   # full task: 80% reward, probabilistic reversal
ENV_80REW_DET = 'ymaze_80Rew_detSwitch'  # 80% reward, block switches every block
ENV_100REW_PROB = 'ymaze_100Rew_probSwitch'  # deterministic reward, probabilistic block switch

TRAIN_FOR_FRAMES = 160_000_000          # per stage and per policy (same counter as {p}/global_step in W&B)
SOURCE_POLICY = 0                       # newest checkpoint_*.pth of this policy is continued
SEEDS = [1111, 2222, 3333, 4444, 5555]
SIZES = {'small': '16_20mb', 'big': '64_60mb'}

# One entry per launch. Each launch = a list of
#   (name of the new runs, previous-stage folder, part of the source run-folder name, env of the new stage)
LAUNCHES = {}
for size_key, size in SIZES.items():
    LAUNCHES[f'2step_stage2_{size_key}'] = [   # 2-step: stage 1 task -> full task
        (f'2step_stage2_from80Rew_detSwitch_{size}',   SR / f'2step_stage1_{size}', ENV_80REW_DET,   ENV_FULL),
        (f'2step_stage2_from100Rew_probSwitch_{size}', SR / f'2step_stage1_{size}', ENV_100REW_PROB, ENV_FULL),
    ]
    LAUNCHES[f'3step_stage2_{size_key}'] = [   # 3-step: each deterministic seed -> BOTH single-uncertainty tasks
        (f'3step_stage2_80Rew_detSwitch_{size}',   SR / f'3step_stage1_{size}', '', ENV_80REW_DET),
        (f'3step_stage2_100Rew_probSwitch_{size}', SR / f'3step_stage1_{size}', '', ENV_100REW_PROB),
    ]
    LAUNCHES[f'3step_stage3_{size_key}'] = [   # 3-step: stage-2 run -> full task
        (f'3step_stage3_from80Rew_detSwitch_{size}',   SR / f'3step_stage2_{size}',
         f'3step_stage2_80Rew_detSwitch_{size}',   ENV_FULL),
        (f'3step_stage3_from100Rew_probSwitch_{size}', SR / f'3step_stage2_{size}',
         f'3step_stage2_100Rew_probSwitch_{size}', ENV_FULL),
    ]
    LAUNCHES[f'det_stage2_{size_key}'] = [
        (f'2step_stage2_fromDet_{size}', SR / f'3step_stage1_{size}', '', ENV_FULL),
    ]

# -------------------------------------------------------------------------------------------------
# 2. Everything that is the same for all jobs.
#    Paste the cli of your STAGE-1 launcher here and make these changes:
#      - remove --env=...                          (set per job below)
#      - remove --train_for_seconds=...            (the frame limit below replaces it)
#      - remove --hl_transfer_checkpoint=... and --oracle_init_checkpoint=...   (set per seed below)
#    d_H, history length, core, hl_is_policy and rnn_size are taken from the source run's config.json.
# -------------------------------------------------------------------------------------------------
COMMON_CLI = (
    f'--train_for_env_steps={TRAIN_FOR_FRAMES} '
    '--wandb_project=ymaze_HighLevelRNN_curriculum_SR '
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
    '--pbt_target_objective=lenweighted_score '
    '--with_number_instruction=True '
    '--save_best_metric=lenweighted_score '
    '--device=cpu '
    '--Hippo_n_feature=16 '
    '--number_instruction_coef=200 '
    '--DG_BN_intercept=2.43 '
    '--depth_sensor=True '
    '--normalize_input=False '
    '--Hippo_L=64 '
    '--Hippo_R=8 '
    '--rnn_size=1208 '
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
# 3. Find the newest checkpoint of each seed in the previous stage
# -------------------------------------------------------------------------------------------------
def latest_checkpoint(stage_dir, name_part, seed, policy=SOURCE_POLICY):
    ckpt_dirs = [d for d in stage_dir.rglob(f'checkpoint_p{policy}')
                 if f'_see_{seed}_' in d.parent.name + '_' and name_part in d.parent.name]
    if len(ckpt_dirs) != 1:
        raise ValueError(f'{stage_dir} | seed {seed} | name part {name_part!r}: expected 1 run, found '
                         f'{[str(d.parent) for d in ckpt_dirs]}')
    files = sorted(ckpt_dirs[0].glob('checkpoint_*.pth'), key=lambda p: int(p.stem.split('_')[-1]))
    if not files:
        raise ValueError(f'No checkpoint_*.pth in {ckpt_dirs[0]}')
    newest = files[-1]
    frames = int(newest.stem.split('_')[-1])
    flag = '' if frames >= TRAIN_FOR_FRAMES else '   <-- below the frame target: did this stage finish?'
    print(f'    seed {seed}: {newest.parent.parent.name}/{newest.parent.name}/{newest.name} '
          f'({frames / 1e6:.1f}M){flag}')
    return str(newest)


# -------------------------------------------------------------------------------------------------
# 4. Build the experiments for every launch named in SR_RUN (comma-separated)
# -------------------------------------------------------------------------------------------------
RUNS = [r.strip() for r in os.environ.get('SR_RUN', '').split(',') if r.strip()]
unknown = [r for r in RUNS if r not in LAUNCHES]
if not RUNS or unknown:
    raise ValueError(f'Set SR_RUN to one or more of {list(LAUNCHES)}, comma-separated (unknown: {unknown})')

_experiments = []
for run in RUNS:
    for name, stage_dir, name_part, env in LAUNCHES[run]:
        print(f'\n{name}: env={env}, continues from {stage_dir} (policy {SOURCE_POLICY})')
        pairs = [[s, latest_checkpoint(stage_dir, name_part, s)] for s in SEEDS]
        grid = ParamGrid([(('seed', 'hl_transfer_checkpoint'), pairs)])
        _experiments.append(Experiment(name, f'--env={env} ' + COMMON_CLI, grid.generate_params(False)))

RUN_DESCRIPTION = RunDescription('SR_next', experiments=_experiments)

#SR_RUN python -m sample_factory.launcher.run --backend=slurm --slurm_workdir=./slurm_grid --slurm_gpus_per_job=0 --slurm_cpus_per_gpu=50 --slurm_sbatch_template=./template.sh --pause_between=1 --slurm_print_only=False --run=sf_working_directories.zeynep.dmlab.experiments.exp_ymaze_SR_curriculum_next --slurm_partition=genoa --slurm_timeout=36:10:00