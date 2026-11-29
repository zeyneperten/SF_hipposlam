#!/usr/bin/env python3
"""Convert W&B caches from frames to agent steps.

The x-axis (_target_steps) and the trial length (tl) are divided by the frame skip.
All other metrics (arm_obedience, flex, highrew_hit, ...) are rates and stay as they are.
Output: <name>_steps.pkl next to the input file.

Units are decided per file:
  'frames' : treated as frames, no test
  'auto'   : frames if the x-axis ends above 60M (frames grid 200M, steps grid 50M)
"""
import copy
import pickle
from pathlib import Path

import numpy as np

FRAMESKIP = 4
OVERWRITE = False           # True: write _steps.pkl again even if it exists
CHECK_WANDB = True          # read env_frameskip of each run from W&B (only if the cache stores run ids)
ENTITY = 'xiaoxionglin-bernstein-center-freiburg'

FILES = {
    '/work/classic/fr_ze12-data2/outputs/HL_RNN_raw/shiftregister/cache_shiftregister_v3_80__arm_obedience.pkl': 'auto',
    '/work/classic/fr_ze12-data2/cache_shiftreg_oracle.pkl': 'frames',   # made 24 Nov: tl = len/75, x-axis in frames
}


def setups(res):
    return {k: e for k, e in res.items() if not k.startswith('_') and isinstance(e, dict)}


def max_tl(res):
    vals = [np.nanmax(e['tl_avg']) for e in setups(res).values() if e.get('tl_avg') is not None]
    return max(vals) if vals else None


def wandb_frameskips(res):
    '''{(env_frameskip, summaries_use_frameskip): [run names]} for runs with a stored id.'''
    import wandb
    api = wandb.Api(timeout=60)
    found = {}
    for e in setups(res).values():
        for name, run in e.get('runs', {}).items():
            if not run.get('id') or not run.get('project'):
                continue
            cfg = api.run(f"{ENTITY}/{run['project']}/{run['id']}").config
            key = (cfg.get('env_frameskip', 4), cfg.get('summaries_use_frameskip', True))
            found.setdefault(key, []).append(name)
    return found


def to_steps(res, fs):
    res = copy.deepcopy(res)
    res['_target_steps'] = np.asarray(res['_target_steps']) / fs
    for e in setups(res).values():
        for key in ('seeds_tl', 'tl_avg', 'tl_sem'):
            if e.get(key) is not None:
                e[key] = np.asarray(e[key]) / fs
        for run in e.get('runs', {}).values():
            if run.get('tl') is not None:
                run['tl'] = np.asarray(run['tl']) / fs
            pp = run.get('per_policy', {}).get('tl', {})
            for p in pp:
                pp[p] = np.asarray(pp[p]) / fs
    res.setdefault('_meta', {}).update(units='agent_steps', frameskip=fs)
    return res


for path, mode in FILES.items():
    f = Path(path)
    out = f.with_name(f.stem + '_steps.pkl')
    print(f'\n== {f.name}  (mode: {mode})')

    if not f.exists():
        print('  not found, skipped'); continue
    if out.exists() and not OVERWRITE:
        print(f'  {out.name} exists, skipped (set OVERWRITE = True to redo)'); continue

    with open(f, 'rb') as fh:
        res = pickle.load(fh)
    if '_target_steps' not in res:
        print(f'  not the standard format (keys: {list(res)[:6]}), skipped'); continue

    x_max = np.asarray(res['_target_steps'])[-1]
    print(f'  setups: {list(setups(res))}')
    print(f'  _meta: {res.get("_meta")}   x max: {x_max/1e6:.0f}M   max trial length: {max_tl(res)}')

    if mode == 'auto' and x_max <= 60e6:
        print('  x-axis ends at or below 60M: already a steps grid, skipped'); continue

    if CHECK_WANDB:
        try:
            found = wandb_frameskips(res)
            if not found:
                print('  no run ids in this cache: frame skip NOT checked (check one run in W&B by hand)')
            for (fs, use), names in found.items():
                print(f'  env_frameskip={fs}, summaries_use_frameskip={use}: {len(names)} runs')
            bad = [k for k in found if k != (FRAMESKIP, True)]
            if bad:
                print(f'  runs with another setting: {bad}. NOT converted.'); continue
        except Exception as ex:
            print(f'  W&B check failed ({ex}): converting with frame skip {FRAMESKIP} anyway')

    conv = to_steps(res, FRAMESKIP)
    with open(out, 'wb') as fh:
        pickle.dump(conv, fh)
    print(f'  -> {out}')
    print(f'     x max now {conv["_target_steps"][-1]/1e6:.0f}M, max trial length now {max_tl(conv):.1f}')