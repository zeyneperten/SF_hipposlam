"""Input-embedding analysis of the high-level shift register.

Each register slot holds one past trial: [one-hot previous mode (2), reward 0/1].
The input MLP (3 -> d_H -> d_H, ReLU) embeds every slot on its own, so we can feed it
the 4 possible trials directly:

    e[m, r] = input_mlp([onehot(m), r])        m in {0, 1}, r in {0, 1}
    d_m     = e[m, 1] - e[m, 0]                 "what a reward does" for mode m
    cos     = cos(d_0, d_1)

    cos ~ +1 : reward coded the same way for both modes (reward kept separate from mode)
    cos ~ -1 : reward pushes the two modes in opposite directions
               (mode x reward combined into evidence for one block)
    cos ~  0 : each mode has its own reward direction

Also saved: the empty-slot embedding e([0,0,0]) and the temporal weights (60 numbers,
slot 0 = most recent trial). Untrained input MLPs with PyTorch's default init are
used as a reference distribution for cos.

Works on Sample Factory checkpoints (*.pth, keys like core.hl_learner.input_mlp.0.weight)
and on bandit manager checkpoints (manager_*.pt, keys like input_mlp.0.weight).
Needs only torch, numpy, pandas and matplotlib.
"""

import argparse
import glob
import os
import re

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

INPUTS = {  # name -> raw slot [z0, z1, r]
    "m0_r0": [1.0, 0.0, 0.0],
    "m0_r1": [1.0, 0.0, 1.0],
    "m1_r0": [0.0, 1.0, 0.0],
    "m1_r1": [0.0, 1.0, 1.0],
    "empty": [0.0, 0.0, 0.0],
}


# ----------------------------------------------------------------------------- loading
def load_hl_weights(path):
    """Return dict with W1, b1, W2, b2 (input MLP) and tw (temporal weights) or None."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
    want = {
        "W1": "input_mlp.0.weight",
        "b1": "input_mlp.0.bias",
        "W2": "input_mlp.2.weight",
        "b2": "input_mlp.2.bias",
        "tw": "temporal_weights.weight",
        "O1": "output_mlp.0.weight",
        "o1": "output_mlp.0.bias",
        "LNw": "output_mlp.1.weight",
        "LNb": "output_mlp.1.bias",
        "O2": "output_mlp.3.weight",
        "o2": "output_mlp.3.bias",
        "Hw": "head.weight",
        "Hb": "head.bias",
    }
    out = {}
    for short, suffix in want.items():
        keys = [k for k in state if k.endswith(suffix) and "hl_learner" in k] or [
            k for k in state if k.endswith(suffix)
        ]
        if not keys:
            return None
        keys.sort(key=lambda k: (not k.startswith("core."), k))
        out[short] = state[keys[0]].detach().float().cpu()
    if out["W1"].shape[1] != 3:
        raise ValueError(f"{path}: input MLP takes {out['W1'].shape[1]} inputs, expected 3 "
                         "(representations=True runs are not supported)")
    return out


def embed(w, x):
    h = F.relu(x @ w["W1"].T + w["b1"])
    return F.relu(h @ w["W2"].T + w["b2"])


def random_input_mlp(d_H, seed):
    torch.manual_seed(seed)
    l1, l2 = torch.nn.Linear(3, d_H), torch.nn.Linear(d_H, d_H)
    return {"W1": l1.weight.data, "b1": l1.bias.data, "W2": l2.weight.data, "b2": l2.bias.data}


def hl_forward(w, reg):
    """reg: (N, 60, 3) register (slot 0 = most recent trial) -> h_latent (N, d_H), P(mode 0) (N,).
    Same computation as HighLevelShiftRegister_Learner.extract_features + head + softmax."""
    N, L, _ = reg.shape
    e = embed(w, reg.reshape(N * L, 3)).reshape(N, L, -1)        # input MLP per slot
    s = torch.einsum("nld,l->nd", e, w["tw"].reshape(-1))         # temporal weights
    x = s @ w["O1"].T + w["o1"]                                    # output MLP
    x = F.layer_norm(x, (x.shape[-1],), w["LNw"], w["LNb"])
    x = F.relu(x)
    h = F.relu(x @ w["O2"].T + w["o2"])
    logits = h @ w["Hw"].T + w["Hb"]
    return h, F.softmax(logits, dim=-1)[:, 0]


def make_histories(n, L, seed=0, block=15, p_switch=0.66, p_high=0.8, p_choose_high=0.8):
    """Realistic 80/20 block-switch histories, so the LayerNorm sees inputs like in the task.
    Mode k is treated as arm k; the label choice does not matter for the measures (they compare
    two histories that differ only in the newest slot)."""
    rng = np.random.default_rng(seed)
    T = L + 3 * block
    reg = np.zeros((n, L, 3), dtype=np.float32)
    for i in range(n):
        high, rows = int(rng.integers(2)), []
        for t in range(T):
            if t > 0 and t % block == 0 and rng.random() < p_switch:
                high = 1 - high
            m = high if rng.random() < p_choose_high else 1 - high
            r = float(rng.random() < (p_high if m == high else 1 - p_high))
            rows.append([1.0 - m, float(m), r])
        reg[i] = np.array(rows[::-1][:L])        # newest first
    return torch.from_numpy(reg)


def output_measures(w, base):
    """Put each of the 4 trials into the newest slot of every base history (older trials shift by one)
    and compare: D_m = h(m, r=1) - h(m, r=0) at the output MLP, and P(mode 0) after each trial."""
    h, p = {}, {}
    for name in ("m0_r0", "m0_r1", "m1_r0", "m1_r1"):
        new = torch.tensor(INPUTS[name]).expand(base.shape[0], 1, 3)
        reg = torch.cat([new, base[:, :-1]], dim=1)
        h[name], p[name] = hl_forward(w, reg)
    D0, D1 = h["m0_r1"] - h["m0_r0"], h["m1_r1"] - h["m1_r0"]
    per_hist = F.cosine_similarity(D0, D1, dim=1, eps=1e-8)
    ok = (D0.norm(dim=1) > 1e-6) & (D1.norm(dim=1) > 1e-6)
    return {
        "out_cos_median": float(per_hist[ok].median()) if ok.any() else float("nan"),
        "out_cos_meanD": cosine(D0.mean(0), D1.mean(0)),
        "out_norm_D0": float(D0.norm(dim=1).mean()),
        "out_norm_D1": float(D1.norm(dim=1).mean()),
        # P(mode 0) on the next trial, after each kind of newest trial (averaged over histories)
        **{f"P_m0_after_{k}": float(v.mean()) for k, v in p.items()},
        # win-stay/lose-shift at the policy: >0 = reward makes the HL repeat that mode
        "stay_effect_m0": float((p["m0_r1"] - p["m0_r0"]).mean()),
        "stay_effect_m1": float(((1 - p["m1_r1"]) - (1 - p["m1_r0"])).mean()),
        # how much P(mode 0) depends on the OLDER history (spread across the base histories)
        "P_m0_sd": float(torch.stack(list(p.values())).std(dim=1).mean()),
        "P_m0_q05": float(torch.cat(list(p.values())).quantile(0.05)),
        "P_m0_q95": float(torch.cat(list(p.values())).quantile(0.95)),
    }


# ----------------------------------------------------------------------------- measures
def cosine(a, b):
    na, nb = a.norm().item(), b.norm().item()
    if na < 1e-8 or nb < 1e-8:
        return float("nan")
    return float((a @ b) / (na * nb))


def measures(w):
    x = torch.tensor(list(INPUTS.values()))
    E = embed(w, x)
    e = dict(zip(INPUTS, E))
    d0, d1 = e["m0_r1"] - e["m0_r0"], e["m1_r1"] - e["m1_r0"]
    row = {
        "cos_d0_d1": cosine(d0, d1),
        "norm_d0": d0.norm().item(),
        "norm_d1": d1.norm().item(),
        # are the two modes told apart at all (no reward / with reward)?
        "cos_e_m0r0_m1r0": cosine(e["m0_r0"], e["m1_r0"]),
        "cos_e_m0r1_m1r1": cosine(e["m0_r1"], e["m1_r1"]),
        # "rewarded m0" vs "unrewarded m1": near +1 if both are coded as the same evidence
        "cos_e_m0r1_m1r0": cosine(e["m0_r1"], e["m1_r0"]),
        "cos_e_m1r1_m0r0": cosine(e["m1_r1"], e["m0_r0"]),
        "norm_empty": e["empty"].norm().item(),
        "n_active_units": int((E[:4].abs().sum(0) > 1e-8).sum()),
        "d_H": E.shape[1],
    }
    return row, {k: v.numpy() for k, v in e.items()}


# ----------------------------------------------------------------------------- finding checkpoints
def frames_from_name(path):
    m = re.search(r"checkpoint_\d+_(\d+)\.pth$", path) or re.search(r"manager_(\d+)\.pt$", path)
    return int(m.group(1)) if m else -1


def find_checkpoints(root, policies, all_ckpts):
    out = []
    for p in policies:
        for ck_dir in sorted(glob.glob(os.path.join(root, "**", f"checkpoint_p{p}"), recursive=True)):
            run = os.path.dirname(ck_dir)
            files = glob.glob(os.path.join(ck_dir, "checkpoint_*.pth"))
            if all_ckpts:
                files += glob.glob(os.path.join(ck_dir, "milestones", "checkpoint_*.pth"))
            files = sorted(set(files), key=frames_from_name)
            if not files:
                continue
            for f in files if all_ckpts else files[-1:]:
                out.append((os.path.relpath(run, root), p, f))
    return out


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", help="train_dir (searched recursively for checkpoint_p*/)")
    ap.add_argument("--files", nargs="*", default=[], help="explicit checkpoint files (.pth or manager .pt)")
    ap.add_argument("--policies", type=int, nargs="*", default=[0])
    ap.add_argument("--all-checkpoints", action="store_true", help="every kept checkpoint + milestones")
    ap.add_argument("--n-random", type=int, default=200, help="untrained input MLPs for the reference")
    ap.add_argument("--n-histories", type=int, default=500, help="base histories for the output-MLP measures")
    ap.add_argument("--out", required=True, help="output folder")    
    args = ap.parse_args()

    todo = find_checkpoints(args.root, args.policies, args.all_checkpoints) if args.root else []
    todo += [(os.path.basename(os.path.dirname(f)) or f, -1, f) for f in args.files]
    if not todo:
        raise SystemExit("no checkpoints found")
    os.makedirs(args.out, exist_ok=True)

    rows, emb, tws, bases = [], {}, {}, {}    
    for run, pol, f in todo:
        w = load_hl_weights(f)
        if w is None:
            print(f"skip (no shift-register input MLP): {f}")
            continue
        row, e = measures(w)
        L = w["tw"].numel()
        if L not in bases:
            bases[L] = make_histories(args.n_histories, L)
        row.update(output_measures(w, bases[L]))
        row.update(run=run, policy=pol, frames=frames_from_name(f), checkpoint=f)
        rows.append(row)
        key = f"{run}|p{pol}|{row['frames']}"
        emb[key] = np.stack([e[k] for k in INPUTS])
        tws[key] = w["tw"].numpy().ravel()
        print(f"{run:70s} p{pol} {row['frames']/1e6:7.1f}M  cos={row['cos_d0_d1']:+.3f}  "
              f"|d0|={row['norm_d0']:.3f} |d1|={row['norm_d1']:.3f}  active={row['n_active_units']}/{row['d_H']}  "
              f"| out_cos={row['out_cos_median']:+.3f}  stay m0={row['stay_effect_m0']:+.3f} m1={row['stay_effect_m1']:+.3f}  "
              f"P(m0) sd={row['P_m0_sd']:.3f} [{row['P_m0_q05']:.2f}, {row['P_m0_q95']:.2f}]")
    df = pd.DataFrame(rows)
    cols = ["run", "policy", "frames"] + [c for c in df.columns if c not in ("run", "policy", "frames", "checkpoint")] + ["checkpoint"]
    df = df[cols]
    df.to_csv(os.path.join(args.out, "embedding_measures.csv"), index=False)
    np.savez(os.path.join(args.out, "embeddings.npz"), inputs=np.array(list(INPUTS)),
             **{f"emb::{k}": v for k, v in emb.items()}, **{f"tw::{k}": v for k, v in tws.items()})

    # untrained reference, same d_H as the trained runs
    ref = []
    for d_H in sorted(df["d_H"].unique()):
        for s in range(args.n_random):
            r, _ = measures(random_input_mlp(int(d_H), s))
            r.update(d_H=int(d_H), seed=s)
            ref.append(r)
    ref = pd.DataFrame(ref)
    ref.to_csv(os.path.join(args.out, "random_init_reference.csv"), index=False)
    print(f"\nrandom init (n={args.n_random}): cos median {ref['cos_d0_d1'].median():+.3f}, "
          f"5-95% [{ref['cos_d0_d1'].quantile(.05):+.3f}, {ref['cos_d0_d1'].quantile(.95):+.3f}]")

    make_plots(df, tws, ref, args.out)
    print(f"saved to {args.out}/")


def make_plots(df, tws, ref, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    last = df.sort_values("frames").groupby(["run", "policy"]).tail(1)

    # 1. cos(d0, d1) per run (latest checkpoint), with the untrained reference
    fig, ax = plt.subplots(figsize=(4, 4))
    rng = np.random.default_rng(0)
    ax.scatter(np.zeros(len(ref)) + rng.uniform(-.15, .15, len(ref)), ref["cos_d0_d1"],
               s=8, color="0.75", label="untrained")
    ax.scatter(np.ones(len(last)) + rng.uniform(-.15, .15, len(last)), last["cos_d0_d1"],
               s=20, color="C0", label="trained (latest)")
    ax.axhline(0, color="0.5", lw=.8, ls=":")
    ax.set(xticks=[0, 1], xticklabels=["untrained", "trained"], ylim=(-1.05, 1.05),
           ylabel=r"cos($d_0$, $d_1$)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "cos_per_run.png"), dpi=150)
    plt.close(fig)

    # 2. cos over training (only if several checkpoints per run)
    if df.groupby(["run", "policy"]).size().max() > 1:
        fig, ax = plt.subplots(figsize=(6, 3.5))
        for (run, pol), g in df.sort_values("frames").groupby(["run", "policy"]):
            ax.plot(g["frames"] / 1e6, g["cos_d0_d1"], lw=1, marker="o", ms=3, alpha=.7)
        ax.axhline(0, color="0.5", lw=.8, ls=":")
        ax.set(xlabel="env frames (M)", ylabel=r"cos($d_0$, $d_1$)", ylim=(-1.05, 1.05))
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "cos_over_training.png"), dpi=150)
        plt.close(fig)

    # 3. input cos vs output cos per run (latest checkpoint)
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.plot([-1, 1], [-1, 1], color="0.6", lw=.8, ls=":")
    ax.scatter(last["cos_d0_d1"], last["out_cos_median"], s=20, color="C0")
    ax.set(xlim=(-1.05, 1.05), ylim=(-1.05, 1.05), xlabel="input MLP: cos($d_0$, $d_1$)",
           ylabel="output MLP: cos($D_0$, $D_1$)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "cos_input_vs_output.png"), dpi=150)
    plt.close(fig)

    # 4. temporal weights of the latest checkpoint of each run (slot 1 = most recent trial)    fig, ax = plt.subplots(figsize=(6, 3.5))
    for _, r in last.iterrows():
        tw = tws[f"{r['run']}|p{r['policy']}|{r['frames']}"]
        ax.plot(np.arange(1, len(tw) + 1), tw, lw=1, alpha=.7)
    ax.axhline(0, color="0.5", lw=.8, ls=":")
    ax.set(xlabel="trials ago (register slot)", ylabel="temporal weight")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "temporal_weights.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()