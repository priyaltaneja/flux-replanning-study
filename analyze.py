"""Turn episode-*.parquet into results.json (and horizon.png for FLUX). Frozen before each model's data was collected.

The chunk length comes from the data: 32 for FLUX, 15 for pi0.5. A parquet with a `model` column is a model run.
Post-data change, removal only: the single-model sizing output was deleted (see outputs/horizon/freeze.txt).
Every efficiency number is in compare.py, where both models are held to the same standard.
"""
import json
import sys
from functools import partial
from pathlib import Path

import matplotlib
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from horizon import (AGES, CENSOR, CHANGES, CHUNK, HZ, NEAR_GRIPPER, RESAMPLES, TOLERANCES, age_sums, ages_for, bootstrap,
                     censor, curves, error, pairs, replicates, rule, staleness, totals)

matplotlib.use('Agg')
from matplotlib import pyplot as plt

COLUMNS = ('episode', 'p', 'replicate', 'seed', 'actions', 'human', 'state', 'motion', 'gripper_change', 'latency_s')
# Published by BFL; read on 2026-12-13 from the page and from the per-GPU data behind its Table 4 and Figure 1.
BFL = dict(
    url='https://bfl.ai/models/flux-3-action',
    latency_caption='Table 4: Median end-to-end latency per predicted action chunk in milliseconds, by GPU and '
                    'serving precision. Prompt text is cached and camera encoding is recomputed for every request.',
    flux_1step_ms={'B200': dict(bf16=41.06, fp8=32.29), 'H200': dict(bf16=60.51, fp8=43.81),
                   'RTX 6000 Pro': dict(bf16=118.8, fp8=91.5), 'RTX 5090': dict(bf16=179.8, fp8=85.43)},
    pi05_bf16_ms={'B200': 31.99, 'H200': 46.96, 'RTX 6000 Pro': 57.7, 'RTX 5090': 34.92}, pi05_chunk_s=1.0,
    claim='the comparison of real-time factor, RTF = Processing time / Chunk duration, depends on the hardware. In '
          'FP8, F3A SD provides a 1.34x through 2.28x speedup over Pi0.5 in BF16 on workstation and datacenter GPUs, '
          'while on consumer GPUs such as RTX 5090 it is 1.15 - 2.42x worse in FP8 and BF16, respectively.',
    basis='Note that this speed advantage is in real-time factor, not latency per call: As a WAM, it can predict a '
          'longer horizon of 2.13s of motion compared to 1.0s for Pi0.5.',
    executed='our FP8 SD checkpoint executed a total of 147802 steps computed in 4741 policy calls: 31.2 steps per '
             'call, so the published success rates and real-time factors are for K close to 32.')
OFFSET = 4  # sensitivity: compare old step a+4 with fresh step 4, so the comparator is not the privileged step 0


def caveats(chunk):
    """The caveats for one chunk length; caveats(32) is the FLUX text."""
    last = ages_for(chunk)[-1]
    reach = max(age for age in ages_for(chunk) if age+OFFSET < chunk)  # last age the step-offset check can pair
    return [
        'Offline and open loop: this is degradation against recorded operator commands, not pure information decay and '
        'not task success; other motions can be valid. K* is a candidate horizon to validate in rollouts.',
        'Seed spread is the distance between two plans from identical inputs. It is shown for scale only: it is not an '
        'irreducible floor and is never subtracted from anything.',
        'Step 0 is a privileged comparator: the fresh plan has seen the frames in between and step 0 sits next to the '
        f'current state. sensitivity.step_offset repeats the comparison at step 4 for ages 4-{reach}.',
        'Target frames differ by age: an age-a pair needs fresh and old plans a frames apart, so short ages have more '
        'targets per window. sensitivity.common_targets keeps only targets that have every age.',
        f'Delta is measured every 4 frames; steps in between are interpolated and steps {last+1}-{chunk-1} reuse Delta({last}).',
        'ci95 is a percentile interval over episode resamples: a resampling sensitivity, not a coverage guarantee.']


def load(root):
    """Read the contract columns; tensors may be Arrow fixed-shape tensors or nested lists."""
    paths = sorted(root.glob('episode-*.parquet'))
    if not paths:
        sys.exit(f'No episode parquets in {root}')
    columns = [*COLUMNS, *({'model'} & set(pq.read_schema(paths[0]).names))]  # pi0.5 runs name their checkpoint
    table, data = pa.concat_tables([pq.read_table(path, columns=columns) for path in paths]), {}
    for name in columns:
        column = table[name].combine_chunks()
        tensor = isinstance(column.type, pa.FixedShapeTensorType)
        data[name] = column.to_numpy_ndarray() if tensor else np.array(column.to_pylist())
    for name, shape in (('actions', (-1, 8)), ('human', (-1, 8)), ('state', (8,))):  # -1: the chunk length in the data
        data[name] = data[name].astype(float).reshape(len(data[name]), *shape)
        assert np.isfinite(data[name]).all(), f'{name} has non-finite values'
    assert data['actions'].shape == data['human'].shape, 'plans and operator commands differ in length'
    # Overlapping windows repeat (episode, p, replicate) with the same seed: keep one, or pairs double count.
    keys = [f'{name}/{p}/{replicate}' for name, p, replicate in zip(data['episode'], data['p'], data['replicate'])]
    _, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
    if not all(np.array_equal(data[name], data[name][first[inverse]]) for name in ('actions', 'human', 'seed')):
        raise ValueError('Conflicting duplicates: one (episode, p, replicate) has two different plans')
    return {name: values[np.sort(first)] for name, values in data.items()}


def clean(value):
    """JSON-ready: arrays to lists, NaN to null, floats rounded to what the data supports."""
    value = value.tolist() if isinstance(value, np.ndarray) else value  # also unwraps 0-d arrays
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    if isinstance(value, (float, np.floating)):
        return round(float(value), 5) if np.isfinite(value) else None
    return value.item() if isinstance(value, np.generic) else value


def analyze(root):
    data = load(root)
    chunk, model = data['actions'].shape[1], ''.join(set(data.get('model', [])))  # FLUX parquets carry no model column
    assert chunk > 4 and model in ('', *data.get('model', [])), f'One model per directory, found {model}'
    ages = ages_for(chunk)
    names, codes = np.unique(data['episode'], return_inverse=True)
    main = data['replicate'] == 0
    flux, hold = error(data['actions'], data['human']), error(data['state'][:, None], data['human'])
    grip = np.abs(data['actions']-data['human'])[..., 7]
    steps = totals(codes[main], len(names), np.stack([flux, hold, grip, np.ones_like(flux)], axis=1)[main])
    first, second = replicates(data)
    spread = error(data['actions'][first], data['actions'][second])
    floor = totals(codes[first], len(names), np.stack([spread, np.ones_like(spread)], axis=1))
    old, fresh, age = pairs(data)

    def stale(mask, offset=0):  # per-episode, per-age sums of [delta, fresh error, pairs, fresh closer]
        mask = mask & (age+offset < chunk)  # old step a+offset and fresh step `offset` target the same frame
        sums, delta = age_sums(flux, old[mask], fresh[mask], age[mask], codes, len(names), offset)
        found = bootstrap(partial(staleness, chunk=chunk), sums)
        if model:  # K* = chunk is a lower bound, never the number
            found = {name: censor(entry, chunk) if 'k_star' in name else entry for name, entry in found.items()}
        return dict(pairs=int(mask.sum()), pairs_by_age=sums[..., 2].sum(0), episodes_by_age=(sums[..., 2] > 0).sum(0),
                    median_delta_rad=[np.median(delta[age[mask] == a]) if (age[mask] == a).any() else np.nan for a in ages],
                    **found)

    everything = np.ones(len(age), bool)
    primary = stale(everything)
    common = np.bincount(fresh)[fresh] == len(ages)  # targets T that have a plan of every age
    moving = data['motion'][fresh] > np.median(data['motion'][fresh])  # covariates are taken at the target frame T
    near = data['gripper_change'][fresh] <= NEAR_GRIPPER
    splits = dict(moving=moving, still=~moving, near_gripper=near, far_gripper=~near)
    if (root/'labs.json').exists():  # {"episode-000123": "AUTOLab", ...}, copied back by the collector
        labs = json.loads((root/'labs.json').read_text())
        lab = np.array([labs.get(name, 'unknown') for name in data['episode'][fresh]])
        splits.update({f'lab_{name}': lab == name for name in np.unique(lab)})
    latency = float(np.median(data['latency_s']))
    result = dict(
        preregistered=dict(rule=rule(chunk), changes=CHANGES, tolerances=TOLERANCES, ages_frames=ages, hz=HZ,
                           resamples=RESAMPLES, near_gripper_frames=NEAR_GRIPPER), caveats=caveats(chunk),
        n=dict(episodes=len(names), plans=int(main.sum()), second_seed_plans=len(second), pairs=len(age)),
        error_by_step=bootstrap(curves, steps, floor),
        staleness=dict(age_frames=ages, age_s=[a/HZ for a in ages], **primary),
        sensitivity=dict(common_targets=stale(common), step_offset=dict(offset=OFFSET, **stale(everything, OFFSET))),
        splits_descriptive={name: stale(mask) for name, mask in splits.items() if mask.any()},
        sizing=dict(measured=dict(
            label='median latency_s in this data: uncompiled BF16 on the rented collection GPU, not BFL\'s serving path',
            latency_s=latency)),
        bfl=BFL)
    if model:  # same method and keys as FLUX (flux_rad is this model's plan error); the head-to-head is compare.py
        result['preregistered'].update(model=model, chunk=chunk, censoring=CENSOR)
        del result['bfl']
        result['sizing'] = dict(note='Sizing against FLUX is in outputs/compare/results.json.', **result['sizing'])
        result['sizing']['measured'].update(label='median latency_s in this data, on the rented collection GPU: not a serving benchmark')
    (root/'results.json').write_text(json.dumps(clean(result), indent=2, allow_nan=False))
    if not model:
        plot(root/'horizon.png', result)  # the FLUX figure; both models are drawn together in compare.png
    return result


def plot(path, result):
    """One figure: left, error by chunk position with its two references; right, the rule and where it lands."""
    blue, orange, aqua, ink, grey = '#257de0', '#f47230', '#00b894', '#191919', '#666666'
    figure, (left, right) = plt.subplots(1, 2, figsize=(12.5, 5.6), layout='constrained')
    steps, by_step = np.arange(CHUNK), result['error_by_step']
    for name, label, color in (('hold_rad', 'hold current state', orange), ('flux_rad', 'FLUX plan', blue),
                               ('seed_spread_rad', 'seed spread (plan vs plan)', aqua)):
        left.plot(steps, by_step[name]['value'], color=color, linewidth=2, label=label)
        left.fill_between(steps, *by_step[name]['ci95'], color=color, alpha=.15, linewidth=0)
    left.set(yscale='log', xlabel=f'Chunk position k (steps at {HZ} Hz)', ylabel='RMS joint error vs operator (rad)',
             title='Error by chunk position')
    left.legend(frameon=False, loc='upper center', bbox_to_anchor=(.5, -.13), ncol=3, fontsize=8)
    left.set_yticks([.02, .05, .1, .2], ['0.02', '0.05', '0.1', '0.2'], minor=False)
    left.minorticks_off()
    stale, ages = result['staleness'], np.array(AGES)
    low, high = 100*stale['delta_relative']['ci95']
    value = 100*stale['delta_relative']['value']
    right.errorbar(ages, value, yerr=[value-low, high-value], fmt='o', color=blue, capsize=3, label='Δ(a): plan aged a vs fresh')
    right.plot(ages+.6, 100*result['sensitivity']['common_targets']['delta_relative']['value'], 's', color=aqua,
               markerfacecolor='white', label='Δ(a), only targets that have every age')
    offset = result['sensitivity']['step_offset']  # presentation only, added after the data: the sensitivity was pre-registered
    value, (low, high) = 100*offset['delta_relative']['value'], 100*offset['delta_relative']['ci95']
    right.errorbar(ages-.6, value, yerr=[value-low, high-value], fmt='D', color=ink, markersize=4, capsize=3,
                   label=f'Δ(a) vs fresh plan step {OFFSET}, not step 0')
    right.plot(steps+1, 100*offset['excess']['value'], color=ink, linewidth=1.5, linestyle=':',
               label=f'Excess(K) vs step {OFFSET}: 10% → K* = {offset["k_star_0.10"]["value"]:.0f} '
                     f'[{offset["k_star_0.10"]["ci95"][0]:.0f}, {offset["k_star_0.10"]["ci95"][1]:.0f}]')
    right.plot(steps+1, 100*stale['excess']['value'], color=orange, linewidth=2, label='Excess(K): mean over executed steps (pre-registered)')
    right.fill_between(steps+1, *(100*stale['excess']['ci95']), color=orange, alpha=.15, linewidth=0)
    for tolerance in TOLERANCES:
        best = stale[f'k_star_{tolerance:.2f}']
        right.axhline(100*tolerance, color=grey, linewidth=1, linestyle='--')
        found = 'not identified' if np.isnan(best['value']) else f'{best["value"]:.0f} [{best["ci95"][0]:.0f}, {best["ci95"][1]:.0f}]'
        right.annotate(f'{tolerance:.0%}: K* = {found}', (CHUNK+.3, 100*tolerance), ha='left', va='center',
                       color=ink, fontsize=8, annotation_clip=False)
    right.set(xlabel='Plan age a / executed horizon K (steps)', ylabel='Extra error over a fresh plan (%)',
              title=f'Extra error of an aged plan, same target frame ({result["n"]["episodes"]} episodes)')
    right.legend(frameon=False, loc='upper center', bbox_to_anchor=(.5, -.13), ncol=2, fontsize=8)
    for axis in (left, right):
        axis.spines[['top', 'right']].set_visible(False)
        axis.grid(axis='y', color='#e5e5e5', linewidth=.8)
        axis.set_xticks(range(0, CHUNK+1, 4))
    figure.savefig(path, dpi=180)
    plt.close(figure)


if __name__ == '__main__':
    analyze(Path(sys.argv[1] if len(sys.argv) > 1 else 'outputs/horizon'))
