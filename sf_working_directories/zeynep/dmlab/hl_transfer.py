"""Initialize a new High-Level RNN run from a prior HLRNN checkpoint."""

import json
from pathlib import Path
import torch

from sample_factory.utils.utils import log


def source_config_path(checkpoint):
    checkpoint = Path(checkpoint).expanduser().resolve()
    if not checkpoint.is_file() or checkpoint.suffix != ".pth":
        raise ValueError(f"HLRNN checkpoint must be an existing .pth file: {checkpoint}")
    if not checkpoint.parent.name.startswith("checkpoint_p"):
        raise ValueError("Checkpoint must be inside a policy-specific checkpoint_pN directory")
    for name in ("config.json", "cfg.json"):
        candidate = checkpoint.parent.parent / name
        if candidate.is_file():
            return checkpoint, candidate
    raise ValueError(f"No config.json or cfg.json found beside {checkpoint.parent}")


def prepare_hl_transfer(cfg):
    """Align architecture with the source HLRNN run before Sample Factory initializes."""
    checkpoint, config_path = source_config_path(cfg.hl_transfer_checkpoint)
    with config_path.open(encoding="utf-8") as handle:
        source = json.load(handle)

    # Validate that source was indeed an HLRNN run
    if source.get("core_name") not in ("BypassSS_HighLevelRNN", "BypassSS_HighLevelLSTM", "BypassSS_HighLevelShiftRegister"):
        raise ValueError(
            f"Unexpected source core_name: {source.get('core_name')}. Expected one of: BypassSS_HighLevelRNN, BypassSS_HighLevelLSTM, BypassSS_HighLevelShiftRegister"
        )

    # Inherit core structural parameters to ensure identical tensor dimensions
    structural = (
        "encoder_conv_architecture",
        "encoder_conv_mlp_layers",
        "encoder_name",
        "encoder_type",
        "decoder_mlp_layers",
        "DG_name",
        "DG_BN_intercept",
        "Hippo_n_feature",
        "Hippo_L",
        "Hippo_R",
        "depth_sensor",
        "hl_K",
        "hl_d_H",
        "hl_history_len",
        "hl_representations",
        "hl_d_rep",
        "hl_DG_mod",
        "Decoder_context_mod",
        "number_instruction_coef",
        "nonlinearity",
    )
    for key in structural:
        if key in source:
            value = int(source[key]) if key in ("Hippo_n_feature", "Hippo_L", "Hippo_R", "hl_K", "hl_d_H") else source[key]
            setattr(cfg, key, value)
            cfg.cli_args[key] = value

    # Learner type and input variant come from the source run, never from the launcher.
    # A source config that lacks a flag predates it, so the flag was off.
    for key in ("hl_is_policy", "hl_mixed_selection", "hl_multiplicative_input", "hl_use_mlp"):
        value = bool(source.get(key, False))
        setattr(cfg, key, value)
        cfg.cli_args[key] = value
    if "hl_mlp_dim" in source:
        cfg.hl_mlp_dim = int(source["hl_mlp_dim"])
        cfg.cli_args["hl_mlp_dim"] = cfg.hl_mlp_dim

    cfg.hl_transfer_checkpoint = str(checkpoint)
    if source.get("core_name") == "BypassSS_HighLevelLSTM":
        cfg.core_name = "BypassSS_HighLevelLSTM"
    elif source.get("core_name") == "BypassSS_HighLevelShiftRegister":
        cfg.core_name = "BypassSS_HighLevelShiftRegister"
    else:
        cfg.core_name = "BypassSS_HighLevelRNN"

    cfg.oracle_context = False
    cfg.hl_dg_from_prev_z = source.get("hl_dg_from_prev_z", True)

    # Calculate exact rnn_size (CA3 + Depth + High-Level state + History + Mode)
    base_size = cfg.Hippo_n_feature * (cfg.Hippo_L + cfg.Hippo_R - 1)
    base_size += 10 if cfg.depth_sensor else 0
    rep_size = (2 * cfg.hl_d_rep) if getattr(cfg, "hl_representations", False) else 0
    event_width = cfg.hl_d_H + cfg.hl_K + 2 + rep_size
    history_size = cfg.hl_history_len * event_width
    if cfg.core_name == "BypassSS_HighLevelLSTM":
        history_size = cfg.hl_history_len * (cfg.hl_K + 1 + rep_size)  # source history length, event = z, reward, [reps]
        lstm_state = 2 * cfg.hl_d_H  # hidden + cell, hl_d_H inherited from the source
        cfg.rnn_size = base_size + lstm_state + rep_size + history_size + cfg.hl_K
    elif cfg.core_name == "BypassSS_HighLevelShiftRegister": #1146 + (hist_len * k+1) + K
        cfg.rnn_size = base_size + rep_size + (cfg.hl_history_len * (cfg.hl_K + 1)) + cfg.hl_K
    else:
        cfg.rnn_size = base_size + cfg.hl_d_H + rep_size + history_size + cfg.hl_K
    cfg.cli_args["rnn_size"] = cfg.rnn_size

    log.info(
        "HLRNN Transfer Prepared: %s (core=%s, K=%d, d_H=%d, history_len=%d, is_policy=%s, DG_mod=%s, rnn_size=%d)",
        checkpoint, cfg.core_name, cfg.hl_K, cfg.hl_d_H, cfg.hl_history_len, cfg.hl_is_policy, cfg.hl_DG_mod, cfg.rnn_size
    )
    return source


def load_hl_checkpoint(actor_critic, checkpoint):
    """Copy controller and high-level RNN tensors into the new ActorCritic model."""
    checkpoint, _ = source_config_path(checkpoint)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    source = payload.get("model", payload)
    target = actor_critic.state_dict()

    prefixes = (
        "obs_normalizer.",
        "encoder.",
        "core.base_core.",
        "core.hl_learner.",   # <--- Transfers HLRNN (RNNCell + Q/Policy Head)
        "decoder.",
        "action_parameterization.",
        "critic_linear.",
        "returns_normalizer.",
    )

    copied = {}
    for key, value in target.items():
        if not any(key.startswith(p) for p in prefixes):
            continue
        if key in source:
            if source[key].shape == value.shape:
                copied[key] = source[key]
            else:
                raise ValueError(
                    f"Shape mismatch for {key}: source {source[key].shape} vs target {value.shape}"
                )
        else:
            log.warning("Tensor %s not in source checkpoint; leaving initialized", key)

    missing, unexpected = actor_critic.load_state_dict(copied, strict=False)
    
    # hl_diversity_classifier is optional, so it is the only expected missing prefix
    allowed_missing = ("hl_diversity_classifier.",)
    real_missing = [k for k in missing if not any(k.startswith(p) for p in allowed_missing)]
    if real_missing:
        log.warning("Some tensors were not found in source: %s", real_missing)

    log.info(
        "Successfully initialized %d tensors from %s (including High-Level RNN). "
        "Optimizer and step counters start fresh at 0.",
        len(copied), checkpoint
    )
    return copied