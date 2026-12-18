from sample_factory.launcher.run_description import Experiment, ParamGrid, RunDescription

# LSTM baseline on the FULL task (80/20 reward, probabilistic block switching), 30 h.
# Derived from exp_ymaze_lstm.py and the 80_lstm_nocontext file. That script was an ORACLE run (it received the true block
# identity); this one is the baseline, so it gets no context input at all.
#
# What changed against exp_ymaze_lstm.py (everything else is identical):
#   --env                        ymaze_hl_100_alt -> ymaze_80          (full task)
#   --train_for_seconds          144000 -> 108000                      (30 h)
#   --oracle_context             True -> False                         (no block identity)
#   --DG_context_mod             concat -> None                        (nothing to inject)
#   --Decoder_context_mod        None (omitted before) -> None, now explicit
#   number_instruction_coef      removed from the grid and the cli     (no instruction used)
#   --reward_input               new, True: the outcome of the last trial as an input. The level keeps this
#                                signal at 1/0 from entering an arm until the next trigger pickup, so the
#                                LSTM sees it on the walk back. Without it the outcome would not be
#                                observable at all and no memory could solve the task.
#   --pbt_target_objective / --save_best_metric   lenweighted_score -> lenweighted_correct_arm
#                                                 (as in all _newpbt runs; needs to exist in the NEMO
#                                                 wrappers/reward_shaping.py, the laptop copy is older)
#   --wandb_project              ymaze_stage0_oracle_v2 -> ymaze_lstm_fulltask
#
# On NEMO, check before launching that ymaze_80 in dmlab_env.py points to the fixed level
# (ymaze_80_final_v2); the copy on the laptop still lists ymaze_80_final.
#
# Launch (the time limit has to exceed the 30 h of training):
# python -m sample_factory.launcher.run --backend=slurm --slurm_workdir=./slurm_lstm_fulltask --slurm_gpus_per_job=0 --slurm_cpus_per_gpu=50 --slurm_sbatch_template=./template.sh --pause_between=1 --slurm_print_only=False --run=sf_working_directories.zeynep.dmlab.experiments.exp_ymaze_lstm_80_nocontext --slurm_partition=cpu --slurm_timeout=32:00:00

_params = ParamGrid(
    [
        # one run per seed; delete seeds here if you only want a single LSTM run
        ("seed", [1111, 2222, 3333, 4444, 5555]),
    ]
)


vstr = "80_lstm_nocontext"
prj = "ymaze_lstm_fulltask"

cli = (
    "--env=ymaze_80 "  # full task: 80/20 reward, probabilistic block switching
    f"--wandb_project={prj} "
    "--train_for_seconds=108000 "  # 30 h
    "--algo=APPO "
    "--gamma=0.99 "
    "--use_rnn=True "
    "--num_workers=8 "
    "--num_envs_per_worker=4 "
    "--worker_num_splits=4 "
    "--num_epochs=1 "
    "--rollout=64 "
    "--recurrence=64 "
    "--batch_size=2048 "
    "--num_batches_per_epoch=2 "
    "--benchmark=False "
    "--max_grad_norm=1.0 "
    "--dmlab_renderer=software "
    "--decorrelate_experience_max_seconds=120 "
    "--nonlinearity=relu "
    "--rnn_type=lstm "
    "--dmlab_extended_action_set=False "
    "--encoder_conv_architecture=layer2_resnet18 "
    "--encoder_conv_mlp_layers=256 "
    "--dmlab_one_task_per_worker=True "
    "--set_workers_cpu_affinity=False "
    "--dmlab_use_level_cache=True "
    "--num_policies=4 "
    "--pbt_replace_reward_gap=0.01 "
    "--pbt_replace_reward_gap_absolute=0.15 "
    "--pbt_period_env_steps=2000000 "
    "--pbt_start_mutation=10000000 "
    "--with_pbt=True "
    "--max_policy_lag=35 "
    "--use_record_episode_statistics=True "
    "--keep_checkpoints=10 "
    "--save_every_sec=120 "
    "--save_milestones_sec=5400 "
    "--decoder_mlp_layers 64 64 "
    "--env_frameskip=4 "
    "--dmlab_navigation_action_set=True "  # better turning
    "--core_name=Default "
    "--rnn_type=lstm "
    "--DG_name=batchnorm_relu "
    "--fix_encoder_when_load=True "
    "--with_wandb=True "
    "--wandb_user=xiaoxionglin-bernstein-center-freiburg "
    "--pbt_mix_policies_in_one_env=False "
    "--pbt_target_objective=lenweighted_correct_arm "
    "--with_number_instruction=True "  # as in the other no-context / full-task runs; oracle_context=False blocks the instruction
    "--save_best_metric=lenweighted_correct_arm "
    "--device=cpu "
    "--Hippo_n_feature=16 "
    "--DG_BN_intercept=2.43 "
    "--depth_sensor=True "
    "--normalize_input=False "
    "--Hippo_L=64 "
    "--Hippo_R=8 "
    "--rnn_size=512 "
    "--save_best_every_sec=30 "
    "--oracle_context=False "  # no block identity: this is the baseline, not the oracle
    "--DG_context_mod=None "
    "--Decoder_context_mod=None "
    "--reward_input=True "  # outcome of the last trial, kept until the next trigger pickup
    "--reward_scale=0.1 "  # LOWERED FROM 1
    "--hl_K=0 "
    "--hl_d_H=0 "
)

_experiments = [
    Experiment(vstr, cli, _params.generate_params(False)),
]

RUN_DESCRIPTION = RunDescription(f"{vstr}", experiments=_experiments)
