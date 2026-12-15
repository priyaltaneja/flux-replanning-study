"""How fast does an action plan (FLUX 3 Action, 32 steps; pi0.5, 15) go stale against the operator? Pure numpy."""
import warnings

import numpy as np

HZ, CHUNK = 15, 32  # control rate; actions per FLUX plan, the default wherever a chunk length is not passed
TOLERANCES = (.10, .25)  # primary, secondary: an effect size, never a p-value
NEAR_GRIPPER = 15  # frames (1 s) from a gripper open/close that count as "near"
RESAMPLES = 2000


def ages_for(chunk):
    """Plan ages (frames) the collection grid can pair against a fresh plan: 4..28 for FLUX, 4, 8, 12 for pi0.5."""
    return tuple(range(4, chunk, 4))


def weights(chunk):
    """Row s weights the measured ages (0, 4, ...) to give step s: linear between ages, flat after the last."""
    ages = ages_for(chunk)
    return np.stack([np.interp(np.arange(chunk), (0, *ages), row) for row in np.eye(len(ages)+1)], axis=1)


def rule(chunk):
    """The decision rule for one chunk length. rule(32) is the FLUX text, fixed before any horizon data existed."""
    last = ages_for(chunk)[-1]
    ages = f'4, 8, ..., {last}' if last > 12 else ', '.join(map(str, ages_for(chunk)))
    return (
        'Metric: RMS error over the 7 joints (rad) between one plan step and the recorded operator command at the same '
        'frame; the gripper is reported separately. It measures degradation against recorded operator commands, which '
        'mixes stale information with motion the operator could have chosen differently. '
        f'Delta(a), a = {ages} frames: over every target frame T that has both a plan made at T-a and a plan made '
        'at T in the same episode, the mean of [error of step a of the old plan] - [error of step 0 of the fresh plan]. '
        'Relative Delta(a) = sum of those differences / sum of the fresh-plan errors. '
        'Excess(K) = mean of relative Delta over the executed steps 0..K-1, with Delta(0) = 0, linear interpolation '
        f'between the measured ages, and Delta({last}) held for steps {last+1}-{chunk-1}. '
        f'Candidate horizon K* (to validate in rollouts, not a guarantee) = the largest K in 1..{chunk} such that '
        'Excess(K\') <= 10% for every K\' <= K; the same with 25% is the secondary answer. '
        'An age with no pairs or zero fresh error is unsupported: Excess(K) is computed only while every age it needs '
        'is supported, and K* is null (not identified) unless a supported Excess actually exceeds the tolerance or K '
        f'reaches {chunk}. '
        'Uncertainty: 95% percentile interval over 2000 bootstrap resamples of whole episodes, a resampling sensitivity; '
        'draws where a quantity is unsupported are dropped and counted. '
        'The tolerance is an effect size, so K* does not shrink as the sample grows. '
        'Splits by motion, gripper proximity and lab, and the common-target and step-offset sensitivity analyses, are '
        'descriptive only and never change K*.')


# Fixed before any horizon data existed. Do not edit after seeing results.
AGES, RULE, WEIGHTS = ages_for(CHUNK), rule(CHUNK), weights(CHUNK)
CHANGES = ('Pre-data fixes after independent review, made before any horizon data existed: unsupported ages no longer '
           'turn K* into 0 (null instead); K* is worded as a candidate; added common-target and step-offset sensitivity '
           'analyses, degrees, the K* bootstrap distribution and valid-draw counts. The primary rule is otherwise unchanged.')
# Added with the pi0.5 comparison, before any pi0.5 data existed. FLUX output is unaffected: it carries no model column.
CENSOR = ('A model run (parquet with a model column) reports K* equal to the chunk length as censored: the plan ended '
          'before Excess crossed the tolerance, so K* is a lower bound, written ">= chunk" and never as the number. '
          'A censored value or interval end is null in value/ci95, flagged in ci95_censored and spelled out in '
          'reported. For these entries ci95 is the empirical 2.5% and 97.5% quantiles of the K* resamples, not '
          'interpolated between values. FLUX\'s own frozen results keep their original interpolated percentiles.')


def error(plan, target):
    """RMS over joints 0-6 per step: one number in rad; dim 7 (gripper, a 0-1 fraction) would not share the unit."""
    return np.sqrt(np.mean((np.asarray(plan, float)-target)[..., :7]**2, axis=-1))


def pairs(data):
    """Rows (old, fresh, age): step `age` of the old plan and step 0 of the fresh plan target the same frame."""
    chunk = data['human'].shape[1]
    ages = ages_for(chunk)
    main = {key: row for row, key in enumerate(zip(data['episode'], data['p'], data['replicate'])) if not key[2]}
    main = {key[:2]: row for key, row in main.items()}
    found = [(main[name, p-age], row, age) for (name, p), row in main.items() for age in ages if (name, p-age) in main]
    if not found:
        raise ValueError(f'No plan pairs: no episode has two replicate-0 plans made 4..{ages[-1]} frames apart')
    old, fresh, age = np.array(found).T
    assert (data['seed'][old] != data['seed'][fresh]).all(), 'paired plans share a seed'
    for gap in ages:  # both rows carry the operator commands for the frames they share; a mismatch is an off-by-one
        match = age == gap
        assert np.array_equal(data['human'][old[match], gap:], data['human'][fresh[match], :chunk-gap]), \
            'operator commands misaligned'
    return old, fresh, age


def replicates(data):
    """Rows (main, second seed) for the same episode and frame: their distance is the model's own spread."""
    main = {key: row for row, key in enumerate(zip(data['episode'], data['p'])) if data['replicate'][row] == 0}
    found = [(main[key], row) for row, key in enumerate(zip(data['episode'], data['p']))
             if data['replicate'][row] == 1 and key in main]
    if not found:
        raise ValueError('No replicate-1 rows with a replicate-0 partner: the seed spread cannot be computed')
    first, second = np.array(found).T
    assert (data['seed'][first] != data['seed'][second]).all(), 'replicates share a seed'
    return first, second


def totals(codes, count, values):
    """Sum `values` within each episode, so a bootstrap can resample episodes without touching rows."""
    out = np.zeros((count, *values.shape[1:]))
    np.add.at(out, codes, values)
    return out


def bootstrap(statistic, *sums, seed=0):
    """Estimate and percentile 95% CI over whole-episode resamples: plans in one episode share scene and targets."""
    count = len(sums[0])
    index = np.random.default_rng(seed).integers(0, count, (RESAMPLES, count))
    with np.errstate(invalid='ignore', divide='ignore'), warnings.catch_warnings():  # an empty cell is NaN, not an error
        warnings.simplefilter('ignore', RuntimeWarning)
        point, draws = statistic(*(s.sum(0) for s in sums)), statistic(*(s[index].sum(1) for s in sums))
        out = {}
        for name in point:  # a draw is valid where the quantity is supported in that resample
            valid = np.isfinite(draws[name])
            out[name] = dict(value=point[name], ci95=np.nanpercentile(draws[name], [2.5, 97.5], axis=0),
                             valid_draws=valid.sum(0))
            if 'k_star' in name:  # K* is discrete, so show where the resamples actually land
                values, counts = np.unique(draws[name][valid], return_counts=True)
                out[name]['distribution'] = {int(value): count/RESAMPLES for value, count in zip(values, counts)}
                out[name]['unidentified_share'] = 1-valid.mean()
        return out


def curves(steps, floor):
    """E(k) by chunk position. `steps` sums [flux, hold, gripper, n] and `floor` sums [distance, n], each by k."""
    return dict(flux_rad=steps[..., 0, :]/steps[..., 3, :], hold_rad=steps[..., 1, :]/steps[..., 3, :],
                gripper_abs=steps[..., 2, :]/steps[..., 3, :], seed_spread_rad=floor[..., 0, :]/floor[..., 1, :])


def age_sums(errors, old, fresh, age, codes, count, offset=0):
    """Per-episode, per-age sums of [delta, fresh error, pairs, fresh closer], and the per-pair deltas.

    Old step age+offset and fresh step `offset` target the same frame; the caller drops pairs past the chunk end.
    """
    ages = ages_for(errors.shape[1])
    delta = errors[old, age+offset]-errors[fresh, offset]
    values = np.zeros((len(age), len(ages), 4))
    values[np.arange(len(age)), np.searchsorted(ages, age)] = np.stack(
        [delta, errors[fresh, offset], np.ones(len(age)), delta > 0], axis=1)
    return totals(codes[fresh], count, values), delta


def staleness(sums, chunk=CHUNK):
    """Delta(a), Excess(K) and K* from per-age sums of [delta, fresh error, pairs, fresh closer]."""
    ages = ages_for(chunk)
    assert sums.shape[-2] == len(ages), 'sums do not match the chunk length'
    delta, fresh, count, closer = np.moveaxis(sums, -1, 0)
    supported = (count > 0) & (fresh > 0)  # no pairs, or a zero denominator, leaves the ratio undefined
    # The mean, not the median: means add up over executed steps, and the large misses are the ones that matter.
    relative = np.where(supported, delta/fresh, np.nan)  # ratio of sums: a per-pair ratio explodes near zero error
    zero = np.zeros_like(relative[..., :1])
    lead = np.cumprod(supported, axis=-1).sum(-1, keepdims=True)  # ages supported without a gap, counted from age 4
    reach = (np.arange(chunk) <= ages[0]*lead) | (lead == len(ages))  # steps interpolated from those ages alone
    by_step = np.concatenate([zero, np.nan_to_num(relative)], axis=-1) @ weights(chunk).T  # NaN must not enter the product
    excess = np.where(reach, np.cumsum(by_step, axis=-1)/np.arange(1, chunk+1), np.nan)  # Excess(K) at index K-1
    mean = np.where(count > 0, delta/count, np.nan)
    result = dict(delta_rad=mean, delta_deg=np.degrees(mean), delta_relative=relative, excess=excess,
                  fresh_rad=np.where(count > 0, fresh/count, np.nan), fresh_closer=np.where(count > 0, closer/count, np.nan))
    for tolerance in TOLERANCES:  # count the leading K that pass, so a later lucky dip cannot extend K*
        passed = np.cumprod(np.nan_to_num(excess, nan=np.inf) <= tolerance, axis=-1).sum(-1, keepdims=True)
        stopper = np.take_along_axis(np.concatenate([excess, zero], axis=-1), passed, axis=-1)  # Excess(K*+1)
        # Stopped by an unsupported step rather than by the tolerance: K* is only a lower bound, so report none.
        result[f'k_star_{tolerance:.2f}'] = np.where(np.isnan(stopper), np.nan, passed)[..., 0]
    return result


def discrete_ci(distribution):
    """95% interval of a bootstrap distribution {value: share}: empirical quantiles, never interpolated between values."""
    values = sorted(distribution)
    if not values:
        return [np.nan, np.nan]
    cumulative = np.cumsum([distribution[value] for value in values])/sum(distribution.values())
    return [float(values[int(np.searchsorted(cumulative, level-1e-9))]) for level in (.025, .975)]


def censor(entry, chunk):
    """A bootstrap K* entry with the chunk length hidden: K* = chunk is a lower bound, reported as '>= chunk'.

    The interval is rebuilt from the K* resamples without interpolation, so an end is either a K some resample
    produced or censored; an interpolated 14.975 can never print as an uncensored 15.
    """
    def show(k):
        return 'not identified' if np.isnan(k) else f'>= {chunk}' if k == chunk else f'{k:.0f}'
    value, ends = entry['value'], np.array(discrete_ci(entry['distribution']))
    return dict(entry, value=np.where(value == chunk, np.nan, value), ci95=np.where(ends == chunk, np.nan, ends),
                ci95_censored=ends == chunk, distribution={show(k): share for k, share in entry['distribution'].items()},
                censored=bool(value == chunk), censored_share=entry['distribution'].get(chunk, 0.),
                reported=f'{show(value)} [{show(ends[0])}, {show(ends[1])}]')
