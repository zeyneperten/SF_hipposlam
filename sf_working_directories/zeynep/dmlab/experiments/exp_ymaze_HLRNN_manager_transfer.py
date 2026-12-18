from sample_factory.launcher.run_description import Experiment, ParamGrid, RunDescription

BANDIT = '/home/fr/fr_ze12/SF_hipposlam/train_dir/hl_bandit'
ORACLE = ('/work/classic/fr_ze12-data2/ymaze_ablation/80_rew/run2_trigRew/train_dir/2_80_trigRew/2_80_trigRew_/'
          '00_2_80_trigRew_see_1111_D.c.mod_sigmoid_D.c.mod_enter/checkpoint_p0/checkpoint_000031560_255590400.pth')

# Size and manager go together: (hl_d_H, hl_history_len, manager checkpoint)
SIZES = [
    #[16, 20, f'{BANDIT}/shift_register_dh16_his20_pg_seed7/manager_000600000.pt'],
    [64, 60, f'{BANDIT}/shift_register_dh64_his60_pg_seed7_mode0R/manager_000600000.pt'],
]

_params = ParamGrid(
    [
        ("seed", [1111, 2222, 3333, 4444, 5555]),
        (("hl_d_H", "hl_history_len", "hl_init_checkpoint"), SIZES),
    ]
)

prj = "ymaze_HighLevelRNN_transfer"
vstr = "NEWPBT_mode0R_3_manager_shiftreg_pg_seed7"

cli = (
    "--env=ymaze_80 "
    f"--wandb_project={prj} "
    "--train_for_env_steps=160000000 "
    "--algo=APPO "
    "--gamma=0.995 "
    "--gae_lambda=0.975 "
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
    "--max_grad_norm=0.0 "
    "--dmlab_renderer=software "
    "--decorrelate_experience_max_seconds=120 "
    "--nonlinearity=relu "
    "--rnn_type=gru "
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
    "--dmlab_navigation_action_set=True "
    "--core_name=BypassSS_HighLevelShiftRegister "
    "--DG_name=batchnorm_relu "
    "--learning_rate=0.0002 "
    "--fix_encoder_when_load=True "
    "--with_wandb=True "
    "--wandb_user=xiaoxionglin-bernstein-center-freiburg "
    "--pbt_mix_policies_in_one_env=False "
    "--pbt_target_objective=lenweighted_correct_arm "
    "--with_number_instruction=True "
    "--save_best_metric=lenweighted_correct_arm "
    "--device=cpu "
    "--Hippo_n_feature=16 "
    "--number_instruction_coef=200 "
    "--DG_BN_intercept=2.43 "
    "--depth_sensor=True "
    "--normalize_input=False "
    "--Hippo_L=64 "
    "--Hippo_R=8 "
    "--save_best_every_sec=30 "
    "--reward_input=False "
    "--DG_context_mod=None "
    "--oracle_context=False "
    "--Decoder_context_mod=enter "
    "--hl_K=2 "
    "--hl_is_policy=True "
    "--reward_scale=0.1 "
    "--hl_DG_mod=sigmoid "
    "--oracle_freeze_controller=False "
    "--hl_dg_from_prev_z=True "
    f"--oracle_init_checkpoint={ORACLE} "
)

_experiments = [Experiment(vstr, cli, _params.generate_params(False))]
RUN_DESCRIPTION = RunDescription(vstr, experiments=_experiments)