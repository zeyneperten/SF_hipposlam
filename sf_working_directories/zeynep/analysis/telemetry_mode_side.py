"""
Mode x side analysis from HL telemetry CSVs (generate_telemetry_HLRNN.py output).

Each completed trial is counted once, with the mode it RAN UNDER:

  row f   hl_mode  = mode after the policy saw obs_f
          info     = from env.step -> describes obs_{f+1}
          context  = INSTR of obs_{f+1}

  On the row where info.outcome_event switches on, the policy has NOT seen that
  outcome yet, so:
      hl_mode            (row f)    -> mode the finished trial ran under
      chosen_arm         (row f)    -> arm reached in that trial (1 = Right, 2 = Left)
      prev_trial_reward  (row f)    -> reward of that trial
      context            (row f-1)  -> instruction shown during that trial
  (the trigger calls setInstruction, so row f already shows the NEXT trial's context)

Trials with chosen_arm == 0 (first trigger of an episode) are skipped.
Context: 1 = Right-high block, 2 = Left-high block.

Usage:
  python mode_side_from_telemetry.py pose_A.csv pose_B.csv ...
  python mode_side_from_telemetry.py "telemetry/**/pose_*.csv" --per-file
  python mode_side_from_telemetry.py run/pose_x.csv --trials-out trials.csv
"""

import argparse
import csv
import glob
import json
import sys
import os
from collections import defaultdict

csv.field_size_limit(sys.maxsize)  # the info column can be long

SIDE = {1: "R", 2: "L"}
HIGH_SIDE = {1: "R", 2: "L"}  # context -> high-reward side


def extract_trials(path):
    """Return one dict per completed trial in a telemetry CSV."""
    trials = []
    prev = {}  # (agent, num_traj) -> (prev_outcome_on, prev_context)
    n_onsets = defaultdict(int)  # (agent, num_traj) -> outcome onsets seen so far
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            key = (row["agent"], row["num_traj"])
            context = int(float(row["context"]))
            info_str = row["info"]

            # cheap check first; only parse the JSON when an outcome may be present
            outcome_on = False
            if "outcome_event" in info_str and "true" in info_str:
                info = json.loads(info_str)
                outcome_on = bool(info.get("outcome_event", False))

            was_on, prev_context = prev.get(key, (False, None))
            if outcome_on and not was_on:  # onset: count each pulse once
                n_onsets[key] += 1
                arm = int(float(row["chosen_arm"]))
                # skip the episode's first trigger: no trial has run yet in this episode
                # (chosen_arm can carry over from the previous episode, and hl_mode there
                #  is argmax of the freshly reset, all-zero mode vector = 0)
                if n_onsets[key] > 1 and arm in SIDE and prev_context is not None:
                    trials.append(
                        {
                            "file": path,
                            "agent": int(row["agent"]),
                            "episode": int(float(row["num_traj"])),
                            "frame": int(float(row["frame"])),
                            "mode": int(float(row["hl_mode"])),
                            "side": SIDE[arm],
                            "context": prev_context,
                            "high_side": HIGH_SIDE.get(prev_context, "?"),
                            "chose_high": SIDE[arm] == HIGH_SIDE.get(prev_context),
                            "reward": float(info.get("prev_trial_reward", float("nan"))),
                        }
                    )
            prev[key] = (outcome_on, context)
    return trials


MAX_LAG = 30  # trials after a switch shown one by one; later trials pooled as ">15"


def add_switch_info(trials):
    """
    Per episode, mark each trial with:
      since_switch  1 = first trial in the new context, 2 = second, ...
      switch_dir    'to L-high' / 'to R-high' after a context change,
                    'episode start' for the first stretch (episodes start Right-high)
      mode_ok       the trial ran under the mode whose side is the high side
                    (mode -> side mapping = majority side of that mode in the same file;
                     None if both modes go to the same side, e.g. a collapsed run)
    Trials must be in file order (as extract_trials returns them).
    """
    # mode -> majority side, per file
    side_counts = defaultdict(lambda: defaultdict(int))
    for t in trials:
        side_counts[(t["file"], t["mode"])][t["side"]] += 1
    mode_side = {k: max(v, key=v.get) for k, v in side_counts.items()}
    sides_per_file = defaultdict(set)
    for (f, _), sd in mode_side.items():
        sides_per_file[f].add(sd)

    last = {}  # (file, agent, episode) -> (context, since, dir)
    for t in trials:
        key = (t["file"], t["agent"], t["episode"])
        if key not in last:
            since, sdir = 1, "episode start"
        else:
            ctx, since, sdir = last[key]
            if t["context"] != ctx:
                since, sdir = 1, ("to L-high" if t["context"] == 2 else "to R-high")
            else:
                since += 1
        last[key] = (t["context"], since, sdir)
        t["since_switch"] = since
        t["switch_dir"] = sdir
        if len(sides_per_file[t["file"]]) < 2:
            t["mode_ok"] = None
        else:
            t["mode_ok"] = mode_side[(t["file"], t["mode"])] == t["high_side"]
    return trials


SWITCH_DIRS = ("to L-high", "to R-high", "episode start")


def latency_rows(trials):
    """{switch_dir: [(label, lag, n, p_mode_ok or None, p_high), ...]} by trial n after a context change."""
    out = {}
    for sdir in SWITCH_DIRS:
        ts = [t for t in trials if t["switch_dir"] == sdir]
        rows = []
        for lag in list(range(1, MAX_LAG + 1)) + [MAX_LAG + 1]:
            if lag <= MAX_LAG:
                sel = [t for t in ts if t["since_switch"] == lag]
                label = str(lag)
            else:
                sel = [t for t in ts if t["since_switch"] > MAX_LAG]
                label = f">{MAX_LAG}"
            if not sel:
                continue
            p_hi = sum(t["chose_high"] for t in sel) / len(sel)
            ok = [t["mode_ok"] for t in sel if t["mode_ok"] is not None]
            p_ok = sum(ok) / len(ok) if ok else None
            rows.append((label, lag, len(sel), p_ok, p_hi))
        if rows:
            out[sdir] = (sum(t["since_switch"] == 1 for t in ts), rows)
    return out


def latency_table(trials):
    """P(right mode) and P(high arm) by trial number after a context switch."""
    print("\nSwitch latency: trial n after a context change (episode start = first block, Right-high)")
    print("  P(mode ok) = trial ran under the mode that goes to the high side")
    if not any(t["mode_ok"] is not None for t in trials):
        print("  (both modes go to the same side here, so only P(high) is shown)")
    for sdir, (n_blocks, rows) in latency_rows(trials).items():
        print(f"\n  {sdir}   ({n_blocks} blocks)")
        print(f"  {'n':>4} {'trials':>7} {'P(mode ok)':>11} {'P(high)':>8}")
        for label, _, n, p_ok, p_hi in rows:
            p_ok_s = f"{p_ok:>11.3f}" if p_ok is not None else f"{'-':>11}"
            print(f"  {label:>4} {n:>7} {p_ok_s} {p_hi:>8.3f}")


def own_switch_rows(trials):
    """
    Hazard of a mode switch vs. the length of the current mode run.

    For consecutive trials t, t+1 of one episode:
      k         = trials in a row the high level has been in its current mode, up to and including t
                  (counted from the episode start if it has not switched yet in that episode)
      switched  = mode(t+1) != mode(t)   (that mode is picked at t's outcome, after seeing t's reward)
    Splits: t rewarded / not rewarded, and t rewarded while in the mode that goes to the high side.
    Returns [(label, k, cells), ...] with cells = {split: (n, p_switch)}.
    """
    events = []  # (k, switched, rewarded, mode_ok)
    by_ep = defaultdict(list)
    for t in trials:
        by_ep[(t["file"], t["agent"], t["episode"])].append(t)
    for ts in by_ep.values():
        k = 0  # length of the current mode run, restarts at every episode
        for a, b in zip(ts, ts[1:]):
            k += 1
            events.append((k, b["mode"] != a["mode"], a["reward"] > 0, a["mode_ok"]))
            if b["mode"] != a["mode"]:
                k = 0

    splits = {
        "all": lambda e: True,
        "rewarded": lambda e: e[2],
        "omitted": lambda e: not e[2],
        "right mode + rewarded": lambda e: e[2] and e[3] is True,
    }
    rows = []
    for k in list(range(1, MAX_LAG + 1)) + [MAX_LAG + 1]:
        sel = [e for e in events if (e[0] == k if k <= MAX_LAG else e[0] > MAX_LAG)]
        if not sel:
            continue
        cells = {}
        for name, f in splits.items():
            ss = [e for e in sel if f(e)]
            cells[name] = (len(ss), sum(e[1] for e in ss) / len(ss) if ss else None)
        rows.append((str(k) if k <= MAX_LAG else f">{MAX_LAG}", k, cells))
    return rows


def own_switch_table(trials):
    print("\nOwn-switch hazard: P(high level switches mode on the next trial) vs trials since its own last switch")
    print("  k = trials in a row in the current mode (from episode start if no switch yet)")
    rows = own_switch_rows(trials)
    names = ["all", "rewarded", "omitted", "right mode + rewarded"]
    head = "".join(f" {'n':>5} {'P(sw)':>6} |" for _ in names)
    print(f"  {'':>4} |" + "".join(f" {nm[:12]:^12} |" for nm in names))
    print(f"  {'k':>4} |" + head)
    for label, _, cells in rows:
        line = f"  {label:>4} |"
        for nm in names:
            n, p = cells[nm]
            line += f" {n:>5} {('%.3f' % p) if p is not None else '-':>6} |"
        print(line)


# ---------------------------------------------------------------------------
# plots (matplotlib is only imported when --plot-dir is given)
# ---------------------------------------------------------------------------
INK = "#3d3d3a"        # axis text / neutral series
MUTED = "#8a8985"      # recessive grid, reference lines
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]  # categorical slots 1-3, fixed order
MIN_N = 10             # points from fewer trials are drawn hollow and faded


def _style_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=INK, labelsize=9)
    ax.grid(axis="y", color="#e6e5e0", linewidth=0.8)
    ax.set_axisbelow(True)


def _line_with_reliability(ax, xs, ys, ns, color, label, linestyle="-"):
    """Line over all points; markers filled where n >= MIN_N, hollow where fewer trials."""
    pts = [(x, y, n) for x, y, n in zip(xs, ys, ns) if y is not None]
    if not pts:
        return
    # the pooled ">MAX_LAG" bin is drawn as a lone marker, not joined to the line
    line_pts = [(a, b) for a, b, _ in pts if a <= MAX_LAG]
    if line_pts:
        ax.plot(*zip(*line_pts), color=color, linewidth=2, linestyle=linestyle, label=label, zorder=3)
    else:
        ax.plot([], [], color=color, linewidth=2, linestyle=linestyle, label=label)
    solid = [(a, b) for a, b, c in pts if c >= MIN_N]
    thin = [(a, b) for a, b, c in pts if c < MIN_N]
    if solid:
        ax.plot(*zip(*solid), "o", color=color, markersize=6, markeredgecolor="white",
                markeredgewidth=1.2, zorder=4)
    if thin:
        ax.plot(*zip(*thin), "o", markerfacecolor="white", markeredgecolor=color,
                markersize=6, markeredgewidth=1.2, alpha=0.6, zorder=4)


def _new_figure(plt, title):
    fig, (ax, axn) = plt.subplots(2, 1, figsize=(8, 5.6), sharex=True,
                                  gridspec_kw={"height_ratios": [3, 1], "hspace": 0.08})
    fig.patch.set_facecolor("white")
    for a in (ax, axn):
        _style_axes(a)
    fig.suptitle(title, x=0.08, ha="left", fontsize=11, color=INK)
    return fig, ax, axn


def _x_axis(axn, xmax, label):
    ticks = list(range(1, MAX_LAG + 1, 2)) + [MAX_LAG + 1]
    axn.set_xticks(ticks)
    axn.set_xticklabels([str(t) if t <= MAX_LAG else f">{MAX_LAG}" for t in ticks])
    axn.set_xlim(0.5, xmax + 0.5)
    axn.set_xlabel(label, color=INK, fontsize=10)


def plot_latency(trials, title, path_stem):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = latency_rows(trials)
    if not data:
        return []
    use_mode = any(t["mode_ok"] is not None for t in trials)
    fig, ax, axn = _new_figure(plt, title)
    width = 0.8 / len(data)
    for i, (sdir, (n_blocks, rows)) in enumerate(data.items()):
        xs = [r[1] for r in rows]
        ys = [r[3] if use_mode else r[4] for r in rows]
        ns = [r[2] for r in rows]
        _line_with_reliability(ax, xs, ys, ns, SERIES[i], f"{sdir} ({n_blocks} blocks)")
        axn.bar([x - 0.4 + width * (i + 0.5) for x in xs], ns, width=width * 0.85,
                color=SERIES[i], alpha=0.75, linewidth=0)
    ax.axvline(15.5, color=MUTED, linestyle=":", linewidth=1)
    ax.text(15.6, 0.99, "block length (15)", color=MUTED, fontsize=8, va="top",
            transform=ax.get_xaxis_transform())
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("P(mode ok)" if use_mode else "P(high arm)", color=INK, fontsize=10)
    ax.legend(frameon=False, fontsize=9, loc="lower right", labelcolor=INK)
    axn.set_ylabel("trials", color=INK, fontsize=9)
    _x_axis(axn, MAX_LAG + 1, "trial n after a context change")
    return _save(fig, plt, path_stem + "_latency")


def plot_own_switch(trials, title, path_stem):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = own_switch_rows(trials)
    if not rows:
        return []
    fig, ax, axn = _new_figure(plt, title)
    xs = [r[1] for r in rows]
    styles = [  # (split, color, linestyle)
        ("all", INK, "-"),
        ("rewarded", SERIES[0], "-"),
        ("omitted", SERIES[1], "-"),
        ("right mode + rewarded", SERIES[2], "--"),
    ]
    has_mode = any(t["mode_ok"] is not None for t in trials)
    ymax = 0.0
    for name, color, ls in styles:
        if name == "right mode + rewarded" and not has_mode:
            continue
        ys = [r[2][name][1] for r in rows]
        ns = [r[2][name][0] for r in rows]
        ymax = max([ymax] + [y for y in ys if y is not None])
        _line_with_reliability(ax, xs, ys, ns, color, f"after: {name}" if name != "all" else "all trials", ls)
    ax.axvline(15, color=MUTED, linestyle=":", linewidth=1)
    ax.text(15.1, 0.99, "15 trials", color=MUTED, fontsize=8, va="top",
            transform=ax.get_xaxis_transform())
    # switch probabilities are usually small: scale to the data, not to 0-1
    ax.set_ylim(0, min(1.05, max(0.2, ymax * 1.15)))
    ax.set_ylabel("P(switch mode on next trial)", color=INK, fontsize=10)
    ax.legend(frameon=False, fontsize=9, loc="best", labelcolor=INK)
    axn.bar(xs, [r[2]["all"][0] for r in rows], width=0.7, color=MUTED, linewidth=0)
    axn.set_ylabel("trials", color=INK, fontsize=9)
    _x_axis(axn, MAX_LAG + 1, "trials since the high level's own last mode switch (k)")
    return _save(fig, plt, path_stem + "_own_switch")


def _save(fig, plt, stem):
    paths = [stem + ".png", stem + ".svg"]
    fig.savefig(paths[0], dpi=200, bbox_inches="tight")
    fig.savefig(paths[1], bbox_inches="tight")
    plt.close(fig)
    return paths


def summarize(trials, title, plot_dir=None, plot_name="ALL"):
    print(f"\n=== {title} ===")
    n = len(trials)
    if n == 0:
        print("no trials found")
        return
    episodes = len({(t["file"], t["agent"], t["episode"]) for t in trials})
    print(f"trials: {n}   episodes: {episodes}")

    by_mode = defaultdict(list)
    for t in trials:
        by_mode[t["mode"]].append(t)

    # 1. P(side | mode)
    print("\nP(side | mode)")
    print(f"{'mode':>4} {'share':>6} {'n':>6} {'P(R)':>6} {'P(L)':>6} {'P(high)':>8} {'reward':>7}")
    for k in sorted(by_mode):
        ts = by_mode[k]
        nk = len(ts)
        p_r = sum(t["side"] == "R" for t in ts) / nk
        p_hi = sum(t["chose_high"] for t in ts) / nk
        rew = sum(t["reward"] for t in ts) / nk
        print(f"{k:>4} {nk / n:>6.3f} {nk:>6} {p_r:>6.3f} {1 - p_r:>6.3f} {p_hi:>8.3f} {rew:>7.2f}")

    # 2. P(side | mode, context): do the modes follow the block or a fixed side?
    print("\nP(side | mode, context)   context 1 = Right-high, 2 = Left-high")
    print(f"{'mode':>4} {'ctx':>4} {'n':>6} {'P(R)':>6} {'P(L)':>6} {'P(high)':>8}")
    for k in sorted(by_mode):
        by_ctx = defaultdict(list)
        for t in by_mode[k]:
            by_ctx[t["context"]].append(t)
        for c in sorted(by_ctx):
            ts = by_ctx[c]
            nc = len(ts)
            p_r = sum(t["side"] == "R" for t in ts) / nc
            p_hi = sum(t["chose_high"] for t in ts) / nc
            print(f"{k:>4} {c:>4} {nc:>6} {p_r:>6.3f} {1 - p_r:>6.3f} {p_hi:>8.3f}")

    # 3. P(mode | context): does the high level pick its mode by block?
    print("\nP(mode | context)")
    ctxs = sorted({t["context"] for t in trials})
    modes = sorted(by_mode)
    print(f"{'ctx':>4} {'n':>6} " + " ".join(f"{'mode' + str(k):>7}" for k in modes))
    for c in ctxs:
        ts = [t for t in trials if t["context"] == c]
        nc = len(ts)
        print(f"{c:>4} {nc:>6} " + " ".join(f"{sum(t['mode'] == k for t in ts) / nc:>7.3f}" for k in modes))

    # 4. how fast the high level follows a block switch
    latency_table(trials)

    # 5. does the high level leave its mode after a fixed number of trials?
    own_switch_table(trials)

    if plot_dir:
        os.makedirs(plot_dir, exist_ok=True)
        stem = os.path.join(plot_dir, plot_name)
        for p in plot_latency(trials, title, stem) + plot_own_switch(trials, title, stem):
            print(f"saved {p}")

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help="telemetry CSVs or glob patterns (quote globs)")
    ap.add_argument("--per-file", action="store_true", help="also print a summary for each CSV")
    ap.add_argument("--trials-out", default=None, help="optional: write the per-trial table to this CSV")
    ap.add_argument("--plot-dir", default=None,
                    help="optional: save latency and own-switch plots (PNG + SVG) to this folder")
    args = ap.parse_args()

    files = []
    for p in args.paths:
        hits = sorted(glob.glob(p, recursive=True))
        files.extend(hits if hits else [p])

    all_trials = []
    for path in files:
        trials = add_switch_info(extract_trials(path))
        all_trials.extend(trials)
        if args.per_file:
            name = os.path.basename(os.path.dirname(os.path.dirname(path))) or os.path.basename(path)
            summarize(trials, path, args.plot_dir, name)

    summarize(all_trials, f"ALL ({len(files)} file(s)): {' '.join(args.paths)}", args.plot_dir, "ALL")

    if args.trials_out:
        cols = ["file", "agent", "episode", "frame", "mode", "side", "context", "high_side", "chose_high", "reward",
                "since_switch", "switch_dir", "mode_ok"]
        with open(args.trials_out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(all_trials)
        print(f"\nwrote {len(all_trials)} trials to {args.trials_out}")


if __name__ == "__main__":
    main()