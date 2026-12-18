"""Resume the copied stage-1 runs (SR_curriculum/<stage>/_long) until 330M frames IN TOTAL.

Launched by launch_stage1_long.sh from the _long folder, with SR_LONG=2step or SR_LONG=alt2.
Grid, order and names are the same as the original stage-1 launch, so every run lands in its copied
folder (e.g. 06_stage1__env_ymaze_80Rew_detSwitch_see_6666_h.d.H_64_h.h.len_60) and Sample Factory
RESUMES it from its checkpoint (env_steps continue from there).

The command line is kept minimal on purpose: everything else comes from each run's own config.json,
so the runs continue with exactly the settings they were trained with. Only train_for_env_steps is
given (command-line values override config.json): training stops once every policy is past 330M frames.

Before anything is launched, this file checks that every run folder exists with a config.json and a
checkpoint per policy, and stops otherwise (so no run can start from scratch by mistake).
"""
import json
import os
import re
from pathlib import Path

from sample_factory.launcher.run_description import Experiment, ParamGrid, RunDescription

TARGET_FRAMES = 330_000_000
ENVS = {                                    # same envs, same order as the original stage-1 grids
    "2step": ["ymaze_80Rew_detSwitch", "ymaze_100Rew_probSwitch"],   # runs 00-09, 10-19
    "alt2": ["ymaze_100_alt2"],                                       # runs 00-09
}
which = os.environ.get("SR_LONG")
if which not in ENVS:
    raise SystemExit(f"Set SR_LONG to one of {list(ENVS)} (got {which!r}).")

_params = ParamGrid(
    [
        ("env", ENVS[which]),
        ("seed", [0000, 1111, 2222, 3333, 4444, 5555, 6666, 7777, 8888, 9999]),
        ("hl_d_H", [64]),
        ("hl_history_len", [60]),
    ]
)

prj = "ymaze_HighLevelRNN_NEW_curriculum_SR"
vstr = "stage1_"                            # same as the original: folders train_dir/stage1_/stage1__/NN_stage1__...

cli = (
    f"--wandb_project={prj} "
    "--algo=APPO "
    f"--train_for_env_steps={TARGET_FRAMES} "
)

_experiments = [Experiment(vstr, cli, _params.generate_params(False))]
RUN_DESCRIPTION = RunDescription(f"{vstr}", experiments=_experiments)

# ---------------------------------------------------------------------------
# Safety check: every run must already exist in ./train_dir (the copied _long runs)
# ---------------------------------------------------------------------------
CKPT_RE = re.compile(r"checkpoint_(\d+)_(\d+)\.pth")
_problems = []
print(f"\nResuming {which} stage-1 runs in {Path('train_dir').resolve()} to {TARGET_FRAMES / 1e6:.0f}M frames in total")
for _cmd, _name, _root, _ in RUN_DESCRIPTION.generate_experiments("./train_dir", makedirs=False):
    run = Path("train_dir") / _root / _name
    cfg_path = run / "config.json"
    if not cfg_path.is_file():
        _problems.append(f"no copied run: {run}")
        continue
    cfg = json.loads(cfg_path.read_text())
    if "_long" not in str(cfg.get("train_dir", "")):
        _problems.append(f"config.json not edited by the copy script: {run}")
    frames = {}
    for pdir in sorted(run.glob("checkpoint_p*")):
        found = [int(m.group(2)) for p in pdir.glob("checkpoint_*.pth") if (m := CKPT_RE.fullmatch(p.name))]
        if found:
            frames[pdir.name] = max(found)
    if not frames:
        _problems.append(f"no checkpoint: {run}")
        continue
    p0 = frames.get("checkpoint_p0")
    print(f"  {_name}: policy 0 at {p0 / 1e6 if p0 else float('nan'):.0f}M, "
          f"policies {min(frames.values()) / 1e6:.0f}-{max(frames.values()) / 1e6:.0f}M")
if _problems:
    raise SystemExit("STOP, nothing launched:\n  " + "\n  ".join(_problems))
