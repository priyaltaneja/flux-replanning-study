"""Head-to-head staleness of FLUX 3 Action and pi0.5 on the same episodes and frames.

Reads outputs/horizon and outputs/horizon-pi05, writes outputs/compare/results.json and compare.png.
Frozen before any pi0.5 data existed: every definition and decision statement below is copied into the output.
"""
import json
import sys
from functools import partial
from pathlib import Path

import matplotlib
import numpy as np

from analyze import BFL, OFFSET, clean, load
from horizon import (HZ, RESAMPLES, TOLERANCES, age_sums, ages_for, bootstrap, censor, discrete_ci, error, pairs, replicates, rule,
                     staleness, totals, weights)

matplotlib.use('Agg')
from matplotlib import pyplot as plt

SHARED = 15  # steps both models plan (pi0.5's whole chunk, 1.0 s); FLUX plans are cut to it for like-for-like numbers
KS = (4, 8, 15)  # executed horizons reported in C1
DECIDE = 8  # the K every decision is made at: openpi's default open-loop horizon (0.53 s)
# What a production run must contain: the FLUX collection, mirrored plan for plan. Anything else raises.
EXPECT = dict(episodes=160, plans=2169, second_seed_plans=482, pairs_ages_4_8_12=5061, flux_rows_dropped=0, pi05_rows_dropped=0,
              same_seed_share=1, state_identical=True, flux_steps=32, pi05_model='pi05_droid_jointpos_polaris')
PREREGISTERED = dict(
    written='Before any pi0.5 data existed; hashes and time in outputs/compare/freeze.txt.',
    same_inputs='Only plans both models made for the same (episode, frame p, replicate) are used, and the operator '
                'commands in the two files must be identical, so both models are graded against one answer key. '
                'Error is RMS over the 7 joints in rad; the gripper is excluded.',
    staleness_rule=rule(SHARED),
    C1='Executed error. E_m(K), K = 4, 8, 15: over every replicate-0 plan, the summed error of steps 0..K-1 against '
       'the operator divided by the number of those steps (rad). D1(K) = E_FLUX(K) - E_pi05(K); negative means FLUX is '
       'closer to the operator. It mixes accuracy and staleness: it is what a customer who executes K steps gets. '
       'Descriptive extra, no decision: E_FLUX(32) over the whole FLUX plan, and E_FLUX(32) - E_pi05(15), the plans '
       'each model executes in BFL\'s setting.',
    C2='Staleness on one footing. FLUX plans are cut to their first 15 steps, so both models use the staleness rule '
       'above unchanged: ages 4, 8, 12, the same target frames, Delta(12) held for steps 13-14. Excess_m(K), K = 1..15, '
       'is relative to model m\'s own fresh step-0 error. D2 = Excess_FLUX(8) - Excess_pi05(8). Because a relative '
       'number depends on each model\'s own fresh error, the same is reported in absolute radians: Delta_m(a), and '
       'ExcessRad_m(K) = the mean over steps 0..K-1 of Delta_m in rad with the same interpolation, defined wherever the '
       'ages it needs have pairs (it does not need a nonzero fresh error, unlike the relative Excess); '
       'D2abs = ExcessRad_FLUX(8) - ExcessRad_pi05(8). K* per model at 10% and 25%: searched over 1..15 for both, and '
       'FLUX\'s own frozen result over 1..32 (flux_native). FLUX\'s Excess(K) cut to 15 steps equals its native value '
       'for K <= 13 and differs only at K = 14, 15, where the native rule interpolates towards Delta(16).',
    C3='Step-offset sensitivity. C2 repeated with step a+4 of the old plan against step 4 of the fresh plan, so the '
       'comparator is not the privileged step 0. Ages 4 and 8 only (12+4 is past pi0.5\'s plan), so Excess is defined '
       'for K <= 9. D3 = Excess_FLUX(8) - Excess_pi05(8) under this comparator.',
    censoring='pi0.5 plans end at step 15. A K* of 15 (for FLUX cut to 15 steps too) means Excess never crossed the '
              'tolerance inside the plan: it is reported as ">= 15", never as 15, with the share of resamples that '
              'were censored; FLUX native is censored at 32 the same way. K* intervals are empirical quantiles of the '
              'resamples, not interpolated, and each end is either a K some resample produced or marked censored. '
              'K* differences use the capped values: exact if neither side is censored, a one-sided bound if one is, '
              'and "undetermined" (null) if both are; their interval is given only when no resample of either model '
              'was censored. They decide nothing. Under the step offset K* can only be identified up to 9; beyond '
              'that it is null (not identified).',
    completeness='A production run must match the FLUX collection exactly: 160 episodes, 2,169 main plans, 482 '
                 'second-seed plans, 5,061 plan pairs at ages 4, 8, 12, no row of either model dropped, identical seeds '
                 'and identical state[p] for every shared plan, 32-step FLUX plans and the named pi0.5 checkpoint. '
                 'Otherwise this file raises and writes nothing. Only the synthetic tests switch the check off.',
    sizing='From BFL\'s published per-call latency (FLUX 1-step FP8 and BF16, pi0.5 BF16; B200, H200, RTX 6000 Pro, '
           'RTX 5090). Compute per second of motion = latency / (K / 15 Hz), BFL\'s real-time factor with the executed '
           'steps as the chunk. flux_advantage = pi0.5\'s figure / FLUX\'s; above 1 means FLUX is cheaper per second of '
           'motion. Three settings: (1) BFL\'s, FLUX K = 32 against pi0.5 K = 15; (2) openpi\'s default, both at K = 8; '
           '(3) each model at its own primary K*, at the 10% and the 25% tolerance (FLUX searched over 1..32, pi0.5 over '
           '1..15). A censored pi0.5 K* is used as 15 because the plan has no further steps; if either K* is not '
           'identified the row is null. Modelled from latency, not measured throughput or task success. '
           'Arithmetic is exact in steps (32/15 and 15/15 s): setting 1 gives 1.35x and 2.29x on RTX 6000 Pro and '
           'H200 FP8; BFL\'s 1.34x and 2.28x come from rounding the FLUX horizon to 2.13 s.',
    decisions=dict(
        rule=f'A difference is "clear" only if its 95% interval excludes zero. The interval is the percentile interval '
             f'over {RESAMPLES} bootstrap resamples of whole episodes, each resample applied to both models (paired). '
             'An interval that includes zero is "not resolved": that is absence of a clear difference, not evidence '
             'that the models are equal. A quantity that cannot be computed is "undefined", which is different again. '
             'No p-values and no other thresholds; verdicts are computed by this file, not chosen after reading the '
             'numbers.',
        C1={'below': 'FLUX is closer to the operator over K executed steps.',
            'above': 'pi0.5 is closer to the operator over K executed steps.',
            'unclear': 'Not resolved at this K: the interval includes zero, which does not show the models are equal.',
            'undefined': 'Undefined at this K.',
            'meaning': 'C1 says which model\'s executed steps are closer to the recorded operator at a matched K, and '
                       'nothing else. BFL\'s efficiency claim counts compute per second of motion and is silent on '
                       'quality; C1 says whether the two models\' steps at that K are of clearly different open-loop '
                       'accuracy. It implies nothing about cost: cost is read from the sizing settings only.'},
        C2={'below': 'pi0.5 goes stale faster over the first 8 steps: its mean extra error over executed steps 0..7, '
                     'relative to its own fresh plan, is clearly larger than FLUX\'s.',
            'above': 'pi0.5 goes stale slower over the first 8 steps: its mean extra error over executed steps 0..7, '
                     'relative to its own fresh plan, is clearly smaller than FLUX\'s.',
            'unclear': 'Not resolved: the interval for D2 includes zero. This does not show the two models age alike.',
            'undefined': 'Undefined: D2 cannot be computed from this data (an age without pairs, or zero fresh error).',
            'opposite': 'Scale-dependent, not called either way: D2 (relative) and D2abs (radians) are both clear and '
                        'disagree in sign.',
            'scope': 'D2 measures one thing: mean relative degradation over 8 executed steps. Its sign does not order '
                     'the two models\' K* (Excess curves can cross, and the tolerance is crossed at other K), and it '
                     'implies nothing about cost or about BFL\'s efficiency claim. Those are read only from K* and '
                     'from sizing settings 2 and 3.',
            'scale': 'A called direction always carries its scale: "on both scales" if D2abs is clear with the same '
                     'sign; "relative scale only" if D2abs is not resolved or undefined (stated in the verdict and in '
                     'the figure); and no direction is called if D2abs is clear with the opposite sign.'},
        C3='A robustness label for a called C2 direction, never a change to it: "holds against step 4" if D3 is clear '
           'with the same sign as D2, "contradicted against step 4" if clear with the opposite sign, "not resolved '
           'against step 4" if D3 includes zero, "undefined against step 4" if D3 cannot be computed, and "n/a" when '
           'C2 calls no direction.',
        efficiency='What the staleness results mean for BFL\'s efficiency claim is read from the sizing table alone. '
                   'BFL\'s claim is setting 1. Setting 2 (both at K = 8) is the per-call latency ratio and uses no '
                   'data from this study. Setting 3 puts each model at its own K*: relative to setting 1, FLUX\'s '
                   'advantage is multiplied by (K*_FLUX / 32) x (15 / K*_pi05), so cutting FLUX short lowers it and '
                   'cutting pi0.5 short raises it. For each GPU and precision in setting 3: "FLUX cheaper per second '
                   'of motion" if the interval for flux_advantage lies above 1, "pi0.5 cheaper per second of motion" '
                   'if it lies below 1, otherwise "not resolved"; "undefined" if either K* is not identified. The '
                   'interval reflects resampling of the two K* only.',
        limits='Nothing here measures pi0.5 beyond 15 steps, closed-loop behaviour or task success. "Stale faster" is '
               'about disagreement with one recorded operator on the first 0.53 s of a plan.'))
VERDICT = dict(below='pi0.5 goes stale faster over the first 8 steps', above='pi0.5 goes stale slower over the first 8 steps',
               unclear='not resolved', undefined='undefined')


def align(flux, pi05):
    """Keep the plans both models made, in one order, and insist they share the answer key."""
    def keys(data):
        return [f'{name}/{p}/{replicate}' for name, p, replicate in zip(data['episode'], data['p'], data['replicate'])]
    _, first, second = np.intersect1d(keys(flux), keys(pi05), return_indices=True)
    if not len(first):
        raise ValueError('The two models share no (episode, p, replicate)')
    report = dict(flux_rows_dropped=len(flux['p'])-len(first), pi05_rows_dropped=len(pi05['p'])-len(second))
    flux, pi05 = ({name: values[rows] for name, values in data.items()} for data, rows in ((flux, first), (pi05, second)))
    if pi05['human'].shape[1] != SHARED or not np.allclose(flux['human'][:, :SHARED], pi05['human'], atol=1e-6):
        raise ValueError(f'Different answer keys: pi0.5 operator commands are not the first {SHARED} of FLUX\'s')
    report.update(same_seed_share=np.mean(flux['seed'] == pi05['seed']), state_identical=np.array_equal(flux['state'], pi05['state']),
                  max_state_difference=np.abs(flux['state']-pi05['state']).max())
    return flux, pi05, report


def sums(data, codes, count):
    """Per-episode sums for one model: by step [error, hold, plans]; by age at step 0 and at step OFFSET."""
    errors, main = error(data['actions'], data['human']), data['replicate'] == 0
    hold = error(data['state'][:, None], data['human'])
    steps = totals(codes[main], count, np.stack([errors, hold, np.ones_like(errors)], axis=1)[main])
    old, fresh, age = pairs(data)
    keep = age+OFFSET < errors.shape[1]
    return (steps, age_sums(errors, old, fresh, age, codes, count)[0],
            age_sums(errors, old[keep], fresh[keep], age[keep], codes, count, OFFSET)[0])


def executed(per_age):
    """Mean over executed steps 0..K-1 (index K-1) of a per-age quantity, interpolated exactly as Excess(K) is.

    An age is supported when it has pairs (a finite mean); K is defined while every age it needs is supported.
    """
    supported = np.isfinite(per_age)
    lead = np.cumprod(supported, axis=-1).sum(-1, keepdims=True)  # ages with pairs, without a gap, from age 4
    reach = (np.arange(SHARED) <= ages_for(SHARED)[0]*lead) | (lead == per_age.shape[-1])
    by_step = np.concatenate([np.zeros_like(per_age[..., :1]), np.nan_to_num(per_age)], axis=-1) @ weights(SHARED).T
    return np.where(reach, np.cumsum(by_step, axis=-1)/np.arange(1, SHARED+1), np.nan)


def head_to_head(flux_steps, pi05_steps, flux_age, pi05_age, flux_offset, pi05_offset, native_steps, native_age, chunk):
    """Every compared quantity from episode sums; one call per resample, so both models always see the same episodes."""
    out = {}

    def both(name, flux, pi05):
        out.update({f'{name}/flux': flux, f'{name}/pi05': pi05, f'{name}/flux_minus_pi05': flux-pi05})

    def mean(steps, K):
        return steps[..., 0, :K].sum(-1)/steps[..., 2, :K].sum(-1)

    both('C1/executed_rad', *(np.stack([mean(steps, K) for K in KS], axis=-1) for steps in (flux_steps, pi05_steps)))
    both('C1/by_step_rad', *(steps[..., 0, :]/steps[..., 2, :] for steps in (flux_steps, pi05_steps)))
    out['C1/hold_by_step_rad'] = flux_steps[..., 1, :]/flux_steps[..., 2, :]
    out['C1/flux_full_plan_rad'] = mean(native_steps, chunk)
    out['C1/flux_full_plan_minus_pi05_15_rad'] = mean(native_steps, chunk)-mean(pi05_steps, SHARED)
    for block, flux, pi05 in (('C2', flux_age, pi05_age), ('C3', flux_offset, pi05_offset)):
        stale = [staleness(model, chunk=SHARED) for model in (flux, pi05)]
        for name in stale[0]:
            both(f'{block}/{name}', stale[0][name], stale[1][name])
        both(f'{block}/excess_rad', *(executed(model['delta_rad']) for model in stale))  # needs pairs, not a nonzero fresh error
    for name, value in staleness(native_age, chunk=chunk).items():
        if 'k_star' in name:
            out[f'C2/{name}/flux_native'] = value
            out[f'sizing/horizon_ratio_{name[-4:]}'] = value/out[f'C2/{name}/pi05']  # FLUX K* / pi0.5 K*, paired
    return out


def side(entry, index=None, zero=0):
    """Where a paired quantity's interval lies: 'below' or 'above' `zero`, 'unclear' if it spans it, 'undefined' if NaN."""
    low, high = (np.asarray(end, float)[() if index is None else index] for end in entry['ci95'])
    return 'undefined' if np.isnan(low+high) else 'below' if high < zero else 'above' if low > zero else 'unclear'


def verdicts(found):
    decisions = PREREGISTERED['decisions']
    relative, absolute, offset = (side(found[f'{block}/{name}/flux_minus_pi05'], DECIDE-1)
                                  for block, name in (('C2', 'excess'), ('C2', 'excess_rad'), ('C3', 'excess')))
    called, opposite = relative in ('below', 'above'), {relative, absolute} == {'below', 'above'}
    scale = ('n/a' if not called else 'on both scales' if absolute == relative else 'no direction called' if opposite
             else f'relative scale only (D2abs {VERDICT[absolute]})')
    verdict = ('scale-dependent: not called either way' if opposite
               else f'{VERDICT[relative]}, {scale.split(" (")[0]}' if called else VERDICT[relative])
    label = ('n/a' if opposite or not called else 'holds against step 4' if offset == relative
             else f'{VERDICT[offset]} against step 4' if offset in ('unclear', 'undefined') else 'contradicted against step 4')
    c1 = {f'K={K}': decisions['C1'][side(found['C1/executed_rad/flux_minus_pi05'], index)] for index, K in enumerate(KS)}
    return dict(C1=c1, C2=dict(verdict=verdict, scale=scale, D2=relative, D2abs=absolute,
                               statement=decisions['C2']['opposite' if opposite else relative], scope=decisions['C2']['scope']),
                C3=dict(label=label, D3=offset))


def sizing(found):
    """Compute per second of motion for both models in the three pre-registered settings; every cost reading lives here."""
    readings = dict(above='FLUX cheaper per second of motion', below='pi0.5 cheaper per second of motion',
                    unclear='not resolved', undefined='undefined')
    reference = SHARED/32  # setting 1's pi0.5 K over FLUX K

    def setting(k_flux, k_pi05, ratio_ci=None, **notes):
        if not (np.isfinite(k_flux) and np.isfinite(k_pi05)):
            return dict(K_flux=k_flux, K_pi05=k_pi05, by_gpu=None, reading='undefined: a K* is not identified', **notes)
        gpus = {}
        for gpu, flux_ms in BFL['flux_1step_ms'].items():
            pi05 = BFL['pi05_bf16_ms'][gpu]/1000/(k_pi05/HZ)
            gpus[gpu] = {precision: dict(
                flux_compute_s_per_motion_s=ms/1000/(k_flux/HZ), pi05_compute_s_per_motion_s=pi05,
                flux_advantage=pi05/(ms/1000/(k_flux/HZ)),
                **({} if ratio_ci is None else dict(
                    flux_advantage_ci95=BFL['pi05_bf16_ms'][gpu]/ms*ratio_ci,
                    reading=readings[side(dict(ci95=BFL['pi05_bf16_ms'][gpu]/ms*ratio_ci), zero=1)])))
                for precision, ms in flux_ms.items()}
        return dict(K_flux=k_flux, K_pi05=k_pi05, flux_advantage_relative_to_setting_1=k_flux/k_pi05*reference, by_gpu=gpus, **notes)

    out = {'1_bfl_setting': setting(32, SHARED), '2_openpi_default': setting(DECIDE, DECIDE)}
    for tolerance in TOLERANCES:
        name = f'k_star_{tolerance:.2f}'
        flux, pi05 = found[f'C2/{name}/flux_native'], found[f'C2/{name}/pi05']
        out[f'3_own_{name}'] = setting(
            flux['value'], pi05['value'], found[f'sizing/horizon_ratio_{name[-4:]}']['ci95'],
            pi05_censored=bool(pi05['value'] == SHARED), pi05_censored_share=pi05['distribution'].get(SHARED, 0.),
            note='flux_advantage_ci95 reflects resampling of the two K* only; latencies are BFL\'s published medians.')
    return out


def k_star_difference(entry, flux, pi05):
    """FLUX K* - pi0.5 K* on capped values: exact, a one-sided bound, or undetermined, depending on who is censored."""
    capped = [model['value'] == SHARED for model in (flux, pi05)]
    status = ('undetermined: both K* are censored, so the capped difference bounds nothing' if all(capped)
              else 'upper bound: pi0.5 is censored, the true difference is at most this' if capped[1]
              else 'lower bound: FLUX is censored, the true difference is at least this' if capped[0]
              else 'not identified' if np.isnan(entry['value']) else 'exact')
    clean_draws = not (flux['distribution'].get(SHARED, 0)+pi05['distribution'].get(SHARED, 0))
    return dict(entry, value=np.nan if all(capped) else entry['value'], status=status,
                ci95=discrete_ci(entry['distribution']) if clean_draws else [np.nan, np.nan],
                ci95_note='empirical quantiles' if clean_draws else 'withheld: some resamples were censored')


def compare(flux_root, pi05_root, out, expect=EXPECT):
    """`expect` is the completeness check for the real run; only synthetic tests pass expect=None."""
    flux, pi05 = load(flux_root), load(pi05_root)
    chunk = flux['actions'].shape[1]
    flux, pi05, report = align(flux, pi05)
    names, codes = np.unique(flux['episode'], return_inverse=True)
    n = dict(episodes=len(names), plans=int((flux['replicate'] == 0).sum()), second_seed_plans=len(replicates(pi05)[0]),
             pairs_ages_4_8_12=len(pairs(pi05)[0]), **report, flux_steps=chunk, pi05_model='/'.join(set(pi05.get('model', ['none']))))
    wrong = {name: (n[name], value) for name, value in (expect or {}).items() if n[name] != value}
    if wrong:
        raise ValueError(f'Incomplete or mismatched collection, (found, expected): {wrong}')
    cut = dict(flux, actions=flux['actions'][:, :SHARED], human=flux['human'][:, :SHARED])
    flux_sums, pi05_sums, native = (sums(model, codes, len(names)) for model in (cut, pi05, flux))
    found = bootstrap(partial(head_to_head, chunk=chunk), *(part for pair in zip(flux_sums, pi05_sums) for part in pair), *native[:2])
    result = dict(
        preregistered=dict(PREREGISTERED, K=KS, decided_at_K=DECIDE, shared_steps=SHARED, ages_frames=ages_for(SHARED),
                           step_offset=OFFSET, tolerances=TOLERANCES, hz=HZ, resamples=RESAMPLES),
        models=dict(flux=f'FLUX 3 Action sd BF16, {chunk} steps', pi05=f'{n["pi05_model"]}, {SHARED} steps'),
        n=n, completeness_checked=bool(expect),
        units='rad = RMS over 7 joints; excess and delta_relative are fractions of the model\'s own fresh error; '
              f'vectors named by_step or excess run over steps or K = 1..{SHARED}; executed_rad runs over K = {KS}; '
              f'per-age vectors run over ages {ages_for(SHARED)} frames at {HZ} Hz.',
        verdicts=verdicts(found), sizing=sizing(found), bfl=BFL)
    for name, entry in found.items():  # 'C2/excess/flux' -> result['C2']['excess']['flux'], K* = chunk hidden
        if 'k_star' in name and name.endswith('flux_minus_pi05'):
            entry = k_star_difference(entry, found[name[:-15]+'flux'], found[name[:-15]+'pi05'])
        elif 'k_star' in name:
            entry = censor(entry, chunk if name.endswith('native') else SHARED)
        *parents, leaf = name.split('/')
        target = result
        for parent in parents:
            target = target.setdefault(parent, {})
        target[leaf] = entry
    out.mkdir(parents=True, exist_ok=True)
    (out/'results.json').write_text(json.dumps(clean(result), indent=2, allow_nan=False))
    plot(out/'compare.png', result)
    return result


def plot(path, result):
    """Left: error by step. Middle: Excess(K), the pre-registered comparison. Right: the same ageing in radians."""
    colors, grey = dict(flux='#257de0', pi05='#f47230'), '#666666'
    labels = dict(flux='FLUX 3 Action (first 15 of 32 steps)', pi05='π0.5 (15 steps)')
    figure, (left, middle, right) = plt.subplots(1, 3, figsize=(15, 5.2), layout='constrained')
    steps, ages = np.arange(SHARED), np.array(ages_for(SHARED))
    left.plot(steps, result['C1']['hold_by_step_rad']['value'], color=grey, linewidth=1.5, linestyle='--', label='hold current state')
    for model, color in colors.items():
        for axis, values, x in ((left, result['C1']['by_step_rad'][model], steps), (middle, result['C2']['excess'][model], steps+1)):
            scale = 100 if axis is middle else 1
            axis.plot(x, scale*values['value'], color=color, linewidth=2, label=labels[model])
            axis.fill_between(x, *(scale*values['ci95']), color=color, alpha=.15, linewidth=0)
        delta = result['C2']['delta_rad'][model]
        shift = -.25 if model == 'flux' else .25
        right.errorbar(ages+shift, delta['value'], yerr=[delta['value']-delta['ci95'][0], delta['ci95'][1]-delta['value']],
                       fmt='o', color=color, capsize=3, label=labels[model])
    for tolerance in TOLERANCES:
        middle.axhline(100*tolerance, color=grey, linewidth=1, linestyle='--')
    verdict = result['verdicts']['C2']
    left.set(yscale='log', xlabel=f'Plan step k (at {HZ} Hz)', ylabel='RMS joint error vs operator (rad)', title='Error by plan step')
    middle.set(xlabel='Executed steps K', ylabel='Mean extra error over a fresh plan (%)',
               title='Excess(K), relative to each model\'s own fresh error')
    figure.suptitle(f'Pre-registered C2 verdict at K = {DECIDE}: {verdict["verdict"]}', fontsize=11)
    right.set(xlabel='Plan age a (steps)', ylabel='Extra error of an aged plan, Δ(a) (rad)', xticks=ages,
              title=f'Staleness in radians ({result["n"]["episodes"]} episodes)')
    left.set_yticks([.02, .05, .1, .2], ['0.02', '0.05', '0.1', '0.2'], minor=False)
    left.minorticks_off()
    for axis in (left, middle, right):
        axis.spines[['top', 'right']].set_visible(False)
        axis.grid(axis='y', color='#e5e5e5', linewidth=.8)
        axis.legend(frameon=False, loc='upper center', bbox_to_anchor=(.5, -.14), ncol=1, fontsize=8)
    figure.savefig(path, dpi=180)
    plt.close(figure)


if __name__ == '__main__':
    given = [argument for argument in sys.argv[1:] if argument != '--synthetic']  # --synthetic: tests only, no completeness check
    compare(*(Path(path) for path in given+['outputs/horizon', 'outputs/horizon-pi05', 'outputs/compare'][len(given):]),
            **({'expect': None} if '--synthetic' in sys.argv else {}))
