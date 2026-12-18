"""
High-level mode analysis from telemetry CSVs, with trials taken from ARM VISITS.

Why arm visits: the level's arm-visit pulses (highrew_hit / highrew_miss / lowrew_hit /
lowrew_miss) are cleared only when the observation is read, so every arm visit is seen
(74 per 75-trial episode; the 75th ends the episode). The outcome_event pulse at the trigger
is missed on about 1 in 4 trials, so counting trials from it gives the wrong trial numbers.

One trial = one row whose info has an arm-visit flag:
  mode       hl_mode in that row = the mode the agent had when it reached the arm
  side       chosen_arm in that row (1 = Right, 2 = Left)
  chose_high highrew_hit or highrew_miss            (set by the level, exact)
  rewarded   highrew_hit or lowrew_hit              (the arm paid out)
  context    the high side, from the level's own flags: Right-high (1) or Left-high (2)
  seen       did the high level get this trial's outcome? = an outcome_event onset between this
             arm visit and the next one (that pulse is the only moment the high level updates)
  mode_valid False for trials before the first seen outcome of the episode (the mode vector is
             still all zero there; hl_mode = argmax of zeros = 0 means nothing)

Trial numbers are real trials: block = trial // 15, so every block is exactly 15 trials.

Outputs (pooled, and per file with --per-file):
  1. outcome visibility + sanity checks (switches after unseen outcomes should be ~0)
  2. P(side | mode), P(side | mode, context), P(mode | context)
  3. switch latency: P(mode ok) by real trial after a context change
  4. own-switch hazard: P(switch on next trial) vs time in the current mode, counted
     a) in real trials and b) in outcomes the high level actually saw (its own clock can only
     count what it sees). Only trials whose outcome was seen can lead to a switch.

Usage:
  python telemetry_trials_armvisit.py "telemetry/16_20mb/**/pose_*.csv"
  python telemetry_trials_armvisit.py "telemetry/16_20mb/**/pose_*.csv" --per-file --plot-dir plots/16_20mb
  python telemetry_trials_armvisit.py run/pose_x.csv --trials-out trials.csv
"""

import argparse
import csv
import glob
import json
import os
import sys
from collections import defaultdict

csv.field_size_limit(sys.maxsize)  # the info column can be long

BLOCK_LEN = 15
SIDE = {1: "R", 2: "L"}
OTHER = {"R": "L", "L": "R"}
ARM_FLAGS = ("highrew_hit", "highrew_miss", "lowrew_hit", "lowrew_miss")


# ---------------------------------------------------------------------------
# 1. trial extraction
# ---------------------------------------------------------------------------
def extract_trials(path):
    """Return one dict per arm visit, in file order."""
    trials = []
    state = {}  # (agent, num_traj) -> per-episode bookkeeping

    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            key = (row["agent"], row["num_traj"])
            st = state.setdefault(key, {"prev_on": False, "pulse_since_arm": False,
                                        "any_pulse": False, "last": None, "n": 0})
            info_str = row["info"]
            # parse the JSON only when some flag may be true (most rows have none)
            info = json.loads(info_str) if '": true' in info_str else {}

            on = bool(info.get("outcome_event", False))
            if on and not st["prev_on"]:          # onset: one pulse = one outcome shown
                st["pulse_since_arm"] = True
                st["any_pulse"] = True
            st["prev_on"] = on

            flags = {k: bool(info.get(k, False)) for k in ARM_FLAGS}
            if not any(flags.values()):
                continue

            # this arm visit closes the previous trial's "seen" status
            if st["last"] is not None:
                st["last"]["seen"] = st["pulse_since_arm"]
            st["pulse_since_arm"] = False

            arm = int(float(row["chosen_arm"]))
            chose_high = flags["highrew_hit"] or flags["highrew_miss"]
            side = SIDE.get(arm)
            if side is None:  # fall back to the level's flags if chosen_arm is missing
                side = "?"
            high_side = side if chose_high else OTHER.get(side, "?")
            t = {
                "file": path,
                "agent": int(row["agent"]),
                "episode": int(float(row["num_traj"])),
                "trial": st["n"],                      # real trial index in the episode, from 0
                "block": st["n"] // BLOCK_LEN,
                "trial_in_block": st["n"] % BLOCK_LEN + 1,
                "frame": int(float(row["frame"])),
                "mode": int(float(row["hl_mode"])),
                "mode_valid": st["any_pulse"],
                "side": side,
                "chose_high": chose_high,
                "rewarded": flags["highrew_hit"] or flags["lowrew_hit"],
                "context": 1 if high_side == "R" else 2 if high_side == "L" else 0,
                "instr": int(float(row["context"])),   # INSTR observation, for a sanity check
                "seen": None,                           # filled at the next arm visit
            }
            st["n"] += 1
            st["last"] = t
            trials.append(t)

    # last trial of each episode: seen only if a pulse came after it (else unknown)
    for st in state.values():
        if st["last"] is not None and st["pulse_since_arm"]:
            st["last"]["seen"] = True
    return trials


def add_derived(trials):
    """mode_ok, since_switch / switch_dir, and own-switch run counters (per file / episode)."""
    # mode -> side by majority, per file (valid trials only)
    counts = defaultdict(lambda: defaultdict(int))
    for t in trials:
        if t["mode_valid"] and t["side"] in ("R", "L"):
            counts[(t["file"], t["mode"])][t["side"]] += 1
    mode_side = {k: max(v, key=v.get) for k, v in counts.items()}
    sides_per_file = defaultdict(set)
    for (f, _), s in mode_side.items():
        sides_per_file[f].add(s)

    by_ep = defaultdict(list)
    for t in trials:
        by_ep[(t["file"], t["agent"], t["episode"])].append(t)

    for (f, _, _), ts in by_ep.items():
        ctx, since, sdir = None, 0, None
        run_real, run_seen, run_mode = 0, 0, None
        for t in ts:
            # context switches (real trials)
            if ctx is None:
                since, sdir = 1, "episode start"
            elif t["context"] != ctx:
                since, sdir = 1, ("to L-high" if t["context"] == 2 else "to R-high")
            else:
                since += 1
            ctx = t["context"]
            t["since_switch"], t["switch_dir"] = since, sdir

            # does this trial run under the mode that goes to the high side?
            if not t["mode_valid"] or len(sides_per_file[f]) < 2:
                t["mode_ok"] = None
            else:
                t["mode_ok"] = mode_side.get((f, t["mode"])) == ("R" if t["context"] == 1 else "L")

            # time in the current mode, in real trials and in seen outcomes (incl. this trial)
            if not t["mode_valid"]:
                run_real, run_seen, run_mode = 0, 0, None
                t["k_real"], t["k_seen"] = None, None
                continue
            if t["mode"] != run_mode:
                run_real, run_seen, run_mode = 0, 0, t["mode"]
            run_real += 1
            run_seen += 1 if t["seen"] else 0
            t["k_real"], t["k_seen"] = run_real, run_seen

        # did the mode change after this trial?
        for a, b in zip(ts, ts[1:]):
            a["next_switch"] = (b["mode"] != a["mode"]) if (a["mode_valid"] and b["mode_valid"]) else None
        ts[-1]["next_switch"] = None
    return trials


# ---------------------------------------------------------------------------
# 2. tables
# ---------------------------------------------------------------------------
def frac(xs):
    xs = list(xs)
    return (sum(xs) / len(xs)) if xs else None


def fmt(p, w=6):
    return f"{p:>{w}.3f}" if p is not None else f"{'-':>{w}}"


def print_checks(trials):
    n = len(trials)
    eps = len({(t["file"], t["agent"], t["episode"]) for t in trials})
    known = [t for t in trials if t["seen"] is not None]
    pairs = [t for t in trials if t["next_switch"] is not None and t["seen"] is not None]
    seen_pairs = [t for t in pairs if t["seen"]]
    unseen_pairs = [t for t in pairs if not t["seen"]]
    instr_ok = frac(t["instr"] == t["context"] for t in trials if t["context"] in (1, 2))
    print(f"trials (arm visits): {n}   episodes: {eps}   trials per episode: {n / eps:.1f}")
    print(f"outcomes seen by the high level: {fmt(frac(t['seen'] for t in known))} "
          f"({sum(t['seen'] for t in known)} of {len(known)})")
    print(f"trials before the first seen outcome (no mode yet, excluded): "
          f"{sum(not t['mode_valid'] for t in trials)}")
    print(f"P(mode switch | outcome seen)   = {fmt(frac(t['next_switch'] for t in seen_pairs))}  (n={len(seen_pairs)})")
    print(f"P(mode switch | outcome unseen) = {fmt(frac(t['next_switch'] for t in unseen_pairs))}  "
          f"(n={len(unseen_pairs)}; should be ~0)")
    print(f"INSTR observation agrees with the level's high side: {fmt(instr_ok)}")


def print_side_tables(trials):
    ts = [t for t in trials if t["mode_valid"] and t["side"] in ("R", "L")]
    if not ts:
        print("no trials with a valid mode")
        return
    n = len(ts)
    by_mode = defaultdict(list)
    for t in ts:
        by_mode[t["mode"]].append(t)

    print("\nP(side | mode)")
    print(f"{'mode':>4} {'share':>6} {'n':>6} {'P(R)':>6} {'P(L)':>6} {'P(high)':>8} {'P(rew)':>7}")
    for k in sorted(by_mode):
        g = by_mode[k]
        p_r = frac(t["side"] == "R" for t in g)
        print(f"{k:>4} {len(g) / n:>6.3f} {len(g):>6} {p_r:>6.3f} {1 - p_r:>6.3f} "
              f"{frac(t['chose_high'] for t in g):>8.3f} {frac(t['rewarded'] for t in g):>7.3f}")

    print("\nP(side | mode, context)   context 1 = Right-high, 2 = Left-high")
    print(f"{'mode':>4} {'ctx':>4} {'n':>6} {'P(R)':>6} {'P(L)':>6} {'P(high)':>8}")
    for k in sorted(by_mode):
        by_ctx = defaultdict(list)
        for t in by_mode[k]:
            by_ctx[t["context"]].append(t)
        for c in sorted(by_ctx):
            g = by_ctx[c]
            p_r = frac(t["side"] == "R" for t in g)
            print(f"{k:>4} {c:>4} {len(g):>6} {p_r:>6.3f} {1 - p_r:>6.3f} {frac(t['chose_high'] for t in g):>8.3f}")

    print("\nP(mode | context)")
    modes = sorted(by_mode)
    print(f"{'ctx':>4} {'n':>6} " + " ".join(f"{'mode' + str(k):>7}" for k in modes))
    for c in sorted({t["context"] for t in ts}):
        g = [t for t in ts if t["context"] == c]
        print(f"{c:>4} {len(g):>6} " + " ".join(f"{frac(t['mode'] == k for t in g):>7.3f}" for k in modes))


SWITCH_DIRS = ("to L-high", "to R-high", "episode start")


def latency_rows(trials, max_lag):
    """{dir: (n_blocks, [(lag, n, p_mode_ok, p_high), ...])}; lag max_lag+1 = pooled '>max_lag'."""
    out = {}
    for sdir in SWITCH_DIRS:
        ts = [t for t in trials if t["switch_dir"] == sdir]
        rows = []
        for lag in range(1, max_lag + 2):
            sel = [t for t in ts if (t["since_switch"] == lag if lag <= max_lag else t["since_switch"] > max_lag)]
            if not sel:
                continue
            ok = [t["mode_ok"] for t in sel if t["mode_ok"] is not None]
            rows.append((lag, len(sel), frac(ok), frac(t["chose_high"] for t in sel)))
        if rows:
            out[sdir] = (sum(t["since_switch"] == 1 for t in ts), rows)
    return out


def print_latency(trials, max_lag):
    print(f"\nSwitch latency: real trial n after a context change (blocks are exactly {BLOCK_LEN} trials;")
    print(f"  n > {BLOCK_LEN} = the next block did not flip). P(mode ok) = in the mode that goes to the high side")
    for sdir, (nb, rows) in latency_rows(trials, max_lag).items():
        print(f"\n  {sdir}   ({nb} blocks)")
        print(f"  {'n':>4} {'trials':>7} {'P(mode ok)':>11} {'P(high)':>8}")
        for lag, n, p_ok, p_hi in rows:
            label = str(lag) if lag <= max_lag else f">{max_lag}"
            print(f"  {label:>4} {n:>7} {fmt(p_ok, 11)} {fmt(p_hi, 8)}")


HAZ_SPLITS = {
    "all": lambda t: True,
    "rewarded": lambda t: t["rewarded"],
    "omitted": lambda t: not t["rewarded"],
    "right mode + rewarded": lambda t: t["rewarded"] and t["mode_ok"] is True,
}


def hazard_rows(trials, kkey, max_lag):
    """P(switch after this trial) vs k, over trials whose outcome the high level saw."""
    ev = [t for t in trials if t["seen"] and t["next_switch"] is not None and t[kkey] is not None]
    rows = []
    for k in range(1, max_lag + 2):
        sel = [t for t in ev if (t[kkey] == k if k <= max_lag else t[kkey] > max_lag)]
        if not sel:
            continue
        cells = {}
        for name, f in HAZ_SPLITS.items():
            g = [t for t in sel if f(t)]
            cells[name] = (len(g), frac(t["next_switch"] for t in g))
        rows.append((k, cells))
    return rows


def print_hazard(trials, kkey, max_lag, what):
    print(f"\nOwn-switch hazard vs {what}")
    print("  P(the high level changes mode for the next trial), over trials whose outcome it saw")
    names = list(HAZ_SPLITS)
    print(f"  {'':>4} |" + "".join(f" {nm[:13]:^13} |" for nm in names))
    print(f"  {'k':>4} |" + "".join(f" {'n':>5} {'P(sw)':>7} |" for _ in names))
    for k, cells in hazard_rows(trials, kkey, max_lag):
        label = str(k) if k <= max_lag else f">{max_lag}"
        print(f"  {label:>4} |" + "".join(f" {cells[nm][0]:>5} {fmt(cells[nm][1], 7)} |" for nm in names))


# ---------------------------------------------------------------------------
# 3. plots (matplotlib is only imported when --plot-dir is given)
# ---------------------------------------------------------------------------
INK = "#3d3d3a"
MUTED = "#8a8985"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]  # categorical slots 1-3, fixed order
MIN_N = 10  # points from fewer trials are drawn hollow and faded


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=INK, labelsize=9)
    ax.grid(axis="y", color="#e6e5e0", linewidth=0.8)
    ax.set_axisbelow(True)


def _figure(plt, title):
    fig, (ax, axn) = plt.subplots(2, 1, figsize=(8, 5.6), sharex=True,
                                  gridspec_kw={"height_ratios": [3, 1], "hspace": 0.08})
    fig.patch.set_facecolor("white")
    _style(ax)
    _style(axn)
    fig.suptitle(title, x=0.08, ha="left", fontsize=11, color=INK)
    return fig, ax, axn


def _line(ax, xs, ys, ns, color, label, max_lag, ls="-"):
    pts = [(x, y, n) for x, y, n in zip(xs, ys, ns) if y is not None]
    line = [(x, y) for x, y, _ in pts if x <= max_lag]  # pooled last bin is not joined
    if line:
        ax.plot(*zip(*line), color=color, linewidth=2, linestyle=ls, label=label, zorder=3)
    else:
        ax.plot([], [], color=color, linewidth=2, linestyle=ls, label=label)
    solid = [(x, y) for x, y, n in pts if n >= MIN_N]
    thin = [(x, y) for x, y, n in pts if n < MIN_N]
    if solid:
        ax.plot(*zip(*solid), "o", color=color, markersize=6, markeredgecolor="white",
                markeredgewidth=1.2, zorder=4)
    if thin:
        ax.plot(*zip(*thin), "o", markerfacecolor="white", markeredgecolor=color,
                markersize=6, markeredgewidth=1.2, alpha=0.6, zorder=4)


def _xaxis(axn, max_lag, label):
    ticks = list(range(1, max_lag + 1, 2)) + [max_lag + 1]
    axn.set_xticks(ticks)
    axn.set_xticklabels([str(t) if t <= max_lag else f">{max_lag}" for t in ticks])
    axn.set_xlim(0.5, max_lag + 1.5)
    axn.set_xlabel(label, color=INK, fontsize=10)


def _vline(ax, x, text):
    ax.axvline(x, color=MUTED, linestyle=":", linewidth=1)
    ax.text(x + 0.1, 0.99, text, color=MUTED, fontsize=8, va="top", transform=ax.get_xaxis_transform())


def _save(fig, plt, stem):
    paths = [stem + ".png", stem + ".svg"]
    fig.savefig(paths[0], dpi=200, bbox_inches="tight")
    fig.savefig(paths[1], bbox_inches="tight")
    plt.close(fig)
    return paths


def plot_latency(trials, title, stem, max_lag):
    data = latency_rows(trials, max_lag)
    if not data:
        return []
    plt = _plt()
    use_mode = any(t["mode_ok"] is not None for t in trials)
    fig, ax, axn = _figure(plt, title)
    w = 0.8 / len(data)
    for i, (sdir, (nb, rows)) in enumerate(data.items()):
        xs = [r[0] for r in rows]
        _line(ax, xs, [r[2] if use_mode else r[3] for r in rows], [r[1] for r in rows],
              SERIES[i], f"{sdir} ({nb} blocks)", max_lag)
        axn.bar([x - 0.4 + w * (i + 0.5) for x in xs], [r[1] for r in rows], width=w * 0.85,
                color=SERIES[i], alpha=0.75, linewidth=0)
    _vline(ax, BLOCK_LEN + 0.5, f"block boundary ({BLOCK_LEN} trials)")
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("P(mode ok)" if use_mode else "P(high arm)", color=INK, fontsize=10)
    ax.legend(frameon=False, fontsize=9, loc="lower right", labelcolor=INK)
    axn.set_ylabel("trials", color=INK, fontsize=9)
    _xaxis(axn, max_lag, "real trial n after a context change")
    return _save(fig, plt, stem + "_latency")


def plot_hazard(trials, title, stem, max_lag, kkey, xlabel, suffix, ref):
    rows = hazard_rows(trials, kkey, max_lag)
    if not rows:
        return []
    plt = _plt()
    fig, ax, axn = _figure(plt, title)
    xs = [r[0] for r in rows]
    has_mode = any(t["mode_ok"] is not None for t in trials)
    styles = [("all", INK, "-", "all seen outcomes"), ("rewarded", SERIES[0], "-", "after: rewarded"),
              ("omitted", SERIES[1], "-", "after: omitted"),
              ("right mode + rewarded", SERIES[2], "--", "after: right mode + rewarded")]
    ymax = 0.0
    for name, color, ls, label in styles:
        if name == "right mode + rewarded" and not has_mode:
            continue
        ys = [r[1][name][1] for r in rows]
        ymax = max([ymax] + [y for y in ys if y is not None])
        _line(ax, xs, ys, [r[1][name][0] for r in rows], color, label, max_lag, ls)
    if ref:
        _vline(ax, ref[0], ref[1])
    ax.set_ylim(0, min(1.05, max(0.2, ymax * 1.15)))  # switch probabilities are usually small
    ax.set_ylabel("P(switch mode on next trial)", color=INK, fontsize=10)
    ax.legend(frameon=False, fontsize=9, loc="best", labelcolor=INK)
    axn.bar(xs, [r[1]["all"][0] for r in rows], width=0.7, color=MUTED, linewidth=0)
    axn.set_ylabel("trials", color=INK, fontsize=9)
    _xaxis(axn, max_lag, xlabel)
    return _save(fig, plt, stem + suffix)


# ---------------------------------------------------------------------------
# 4. main
# ---------------------------------------------------------------------------
def summarize(trials, title, max_lag, plot_dir=None, plot_name="ALL"):
    print(f"\n=== {title} ===")
    if not trials:
        print("no trials found")
        return
    print_checks(trials)
    print_side_tables(trials)
    print_latency(trials, max_lag)
    print_hazard(trials, "k_real", max_lag, "real trials in the current mode (k)")
    print_hazard(trials, "k_seen", max_lag, "outcomes seen in the current mode (k) = the high level's own count")

    if plot_dir:
        os.makedirs(plot_dir, exist_ok=True)
        stem = os.path.join(plot_dir, plot_name)
        saved = plot_latency(trials, title, stem, max_lag)
        saved += plot_hazard(trials, title, stem, max_lag, "k_real",
                             "real trials since the high level's own last mode switch (k)",
                             "_own_switch_real", (BLOCK_LEN, f"{BLOCK_LEN} trials"))
        saved += plot_hazard(trials, title, stem, max_lag, "k_seen",
                             "outcomes seen since the high level's own last mode switch (k)",
                             "_own_switch_seen", None)
        for p in saved:
            print(f"saved {p}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help="telemetry CSVs or glob patterns (quote globs)")
    ap.add_argument("--per-file", action="store_true", help="also print (and plot) each CSV")
    ap.add_argument("--max-lag", type=int, default=30, help="trials shown one by one (default 30)")
    ap.add_argument("--trials-out", default=None, help="write the per-trial table to this CSV")
    ap.add_argument("--plot-dir", default=None, help="save plots (PNG + SVG) to this folder")
    args = ap.parse_args()

    files = []
    for p in args.paths:
        hits = sorted(glob.glob(p, recursive=True))
        files.extend(hits if hits else [p])

    all_trials = []
    for path in files:
        trials = add_derived(extract_trials(path))
        all_trials.extend(trials)
        if args.per_file:
            name = os.path.basename(os.path.dirname(os.path.dirname(path))) or os.path.basename(path)
            summarize(trials, path, args.max_lag, args.plot_dir, name)

    summarize(all_trials, f"ALL ({len(files)} file(s)): {' '.join(args.paths)}", args.max_lag, args.plot_dir, "ALL")

    if args.trials_out:
        cols = ["file", "agent", "episode", "trial", "block", "trial_in_block", "frame", "mode", "mode_valid",
                "side", "chose_high", "rewarded", "context", "instr", "seen", "since_switch", "switch_dir",
                "mode_ok", "k_real", "k_seen", "next_switch"]
        with open(args.trials_out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(all_trials)
        print(f"\nwrote {len(all_trials)} trials to {args.trials_out}")


if __name__ == "__main__":
    main()