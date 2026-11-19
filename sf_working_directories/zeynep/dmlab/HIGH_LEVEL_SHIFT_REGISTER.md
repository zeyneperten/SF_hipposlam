# High-Level Shift Register Core Architecture

## 1. Overview & Motivation
The **`HighLevelShiftRegisterWrapperCore`** (`BypassSS_HighLevelShiftRegister`) replaces the previous vanilla `nn.RNNCell` high-level controller with an explicit **20-slot episodic FIFO Shift Register**.

### Why Shift Register?
1. **Zero Vanishing/Exploding Gradients:** BPTT through time is eliminated for the high-level memory. Every past trial has direct feedforward gradient flow into the decision layers.
2. **Factored Memory Architecture:** Decouples trial-feature encoding ("what happened") from temporal recency/discounting ("how long ago it happened").
3. **Biological Realism:** Directly mirrors the **Hippocampus (DG/CA3) $\to$ Lateral Entorhinal Cortex (LEC) $\to$ Medial Prefrontal Cortex (mPFC)** reversal-learning circuit in rodents.
4. **Lean Memory Footprint:** Removes redundant starting hidden states ($h_{\text{before}}$) and duplicate buffers, cutting the high-level memory from 400 floats down to 60 floats.

---

## 2. Configuration & Exact Dimensions

| Parameter | Value | Description |
| :--- | :--- | :--- |
| **`hl_K`** | `2` | Number of latent high-level modes ($z_0, z_1$) |
| **`hl_history_len`** | `20` | Number of completed trial slots stored in episodic memory |
| **`hl_d_H`** | `16` | Unified latent embedding dimension (Input MLP & Output MLP) |
| **Raw Event Width** | `3` | `hl_K + 1` = $[z_0, z_1, \text{reward}]$ per trial slot |
| **Shift Register Size** | `60` | $20 \times 3 = 60$ floats stored in `rnn_states` |
| **Low-Level Base State**| `1146` | 1136 CA3 register + 10 depth sensor features |
| **Active Mode ($z$)** | `2` | Current one-hot mode conditioning the decoder |
| **Total `rnn_size`** | **`1208`** | $1146 + 60 + 2 = \mathbf{1208}$ *(or 1210 if 2 bypass features used)* |

---

## 3. Neural Architecture & Dataflow

```
                    [Trial Outcome Event: z_prev, reward]
                                     │ (size 3)
                                     ▼
                    ┌─────────────────────────────────┐
                    │            INPUT MLP            │  (DG / CA3 Pattern Separation)
                    │        (3 -> 16 -> 16)          │  Encodes each trial independently
                    └────────────────┬────────────────┘
                                     │ Embedding per trial (16 floats)
                                     ▼
      ┌──────────────────────────────────────────────────────────────┐
      │               20-SLOT SHIFT REGISTER MEMORY                  │  (CA3 Episodic Traces)
      │  Slot 0: Trial t-1 (most recent)                             │  Stored in rnn_states (60 floats)
      │  Slot 1: Trial t-2                                           │  Ticks only on outcome_mask == True
      │  ...                                                         │
      │  Slot 19: Trial t-20 (oldest)                                │
      └──────────────────────────────┬───────────────────────────────┘
                                     │ Matrix of shape [20 slots, 16 features]
                                     ▼
                    ┌─────────────────────────────────┐
                    │        TEMPORAL WEIGHTING       │  (LEC Temporal Filter / Time Cells)
                    │  w = [w0, w1, ..., w19] (20->1) │  Learns recency, decay, & change detection
                    └────────────────┬────────────────┘
                                     │ Context summary vector (16 floats)
                                     ▼
                    ┌─────────────────────────────────┐
                    │           OUTPUT MLP            │  (mPFC Local Recurrent Circuit)
                    │        (16 -> 16 -> 16)         │  Strictly symmetric d_H dimension
                    └────────────────┬────────────────┘
                                     │
                                     ▼
                    ┌─────────────────────────────────┐
                    │          DECISION HEAD          │  (mPFC Rule / Mode Latching)
                    │             (16 -> 2)           │  Outputs Q-values or Policy Logits
                    └─────────────────────────────────┘
```

---

## 4. Key Mechanisms

### 1. Slow, Event-Driven Timescale
* On **navigation frames** ($\approx 99\%$ of steps): `outcome_mask == False`. The shift register is completely frozen (`reg_new = reg_prev`).
* On **outcome frames**: `outcome_mask == True`. Existing slots shift right by 1, dropping slot 19 and prepending the new completed trial to slot 0.

### 2. Dual Loss Compatibility
* **Q-Learning (`hl_is_policy=False`):** Output head produces raw Q-values $\to$ sampled with temperature $\tau$ $\to$ optimized via Mean Squared Error (`q_loss`).
* **Policy Gradient (`hl_is_policy=True`):** Output head produces policy logits $\to$ sampled via categorical distribution $\to$ optimized via REINFORCE with moving baseline (`high_level_policy_loss`).

### 3. Non-Contiguous Reshape Safety
* All tensor restructuring inside `HighLevelShiftRegister_Learner` uses `.reshape()` rather than `.view()` to guarantee compatibility with sliced BPTT minibatches (`actor_history_seq[t]`).

---

## 5. File & Component Integration Checklist

1. **`custom_highlevelRNN.py`:**
   * Implements `HighLevelShiftRegister_Learner`.
   * Encapsulates `input_mlp`, `temporal_weights`, `output_mlp`, and `head`.
2. **`custom_core.py`:**
   * Implements `HighLevelShiftRegisterWrapperCore`.
   * Registered under `core_name == "BypassSS_HighLevelShiftRegister"`.
3. **`sample_factory/algo/utils/shared_buffers.py`:**
   * Line 89: Allocates `hl_z` in shared memory when `core_name == "BypassSS_HighLevelShiftRegister"`.
4. **`sample_factory/algo/learning/learner.py`:**
   * Lines 572 & 585: Forwards `mb.hl_z` and appends `history` to `head_outputs` during learner BPTT.
5. **`custom_actor_critic.py`:**
   * Lines 62 & 81: Records `result_dict["hl_z"]` during inference rollouts.
6. **`train_hipposlam.py`:**
   * Line 57: Registers `make_hipposlam_actor_critic` for `BypassSS_HighLevelShiftRegister`.
