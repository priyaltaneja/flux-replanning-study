import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import analyze
from horizon import AGES, CHUNK, RESAMPLES, bootstrap, error, pairs, replicates, staleness, totals

REPO = Path(analyze.__file__).parent


def episodes(plan, count=6, windows=2, tensors=True, chunk=CHUNK, model=None):
    """Contract-shaped tables: per window 9 plans at p = t0, t0+4, ..., t0+32 and a second seed at both ends."""
    rng = np.random.default_rng(0)
    for index in range(count):
        frames = 40 + 80*windows
        operator = np.cumsum(rng.normal(0, .01, (frames, 8)), axis=0).astype(np.float32)
        state = np.roll(operator, 1, axis=0)  # the arm trails the command by one frame
        rows = []
        for window in range(windows):
            t0 = 8 + 80*window
            for p, replicate in [(t0+4*j, 0) for j in range(9)] + [(t0, 1), (t0+32, 1)]:
                full = operator[p:p+CHUNK]  # plans are drawn at 32 steps and cut, so every chunk length sees one rng stream
                human = full[:chunk]
                rows.append(dict(
                    episode=f'episode-{index:06d}', window=window, t0=t0, p=p, replicate=replicate,
                    seed=hash((index, p, replicate)) % 2**31, human=human,
                    actions=plan(full, rng)[:chunk].astype(np.float32), state=state[p],
                    motion=float(np.linalg.norm(state[p+6, :7]-state[p-6, :7])), gripper_change=(p*7) % 40,
                    latency_s=3.5, **({'model': model} if model else {})))
        columns = {name: [row[name] for row in rows] for name in rows[0]}
        for name in ('actions', 'human', 'state'):
            values = np.stack(columns[name])
            columns[name] = (pa.FixedShapeTensorArray.from_numpy_ndarray(values) if tensors
                             else pa.array(values.tolist(), pa.list_(pa.list_(pa.float32())) if values.ndim == 3
                                           else pa.list_(pa.float32())))
        yield f'episode-{index:06d}.parquet', pa.table(columns)


def write(root, **options):
    for name, table in episodes(**options):
        pq.write_table(table, root/name)
    return root


def exact(human, rng):
    return human


def ageing(human, rng):  # error = .01 rad * (1 + .019 k) on every joint, so everything below is known exactly
    return human + .01*(1+.019*np.arange(len(human)))[:, None]


def noisy(human, rng):
    return human + rng.normal(0, .01, human.shape)*(1+.1*np.arange(len(human)))[:, None]


def test_error_is_rms_over_joints_and_ignores_gripper():
    plan, target = np.zeros((CHUNK, 8)), np.zeros((CHUNK, 8))
    plan[:, :7], plan[:, 7] = .2, 99
    assert np.allclose(error(plan, target), .2)


def test_exact_shifted_copies_have_zero_delta(tmp_path):
    result = analyze.analyze(write(tmp_path, plan=exact))
    assert np.all(result['staleness']['delta_rad']['value'] == 0)
    assert np.all(result['error_by_step']['flux_rad']['value'] == 0)
    assert np.all(result['error_by_step']['seed_spread_rad']['value'] == 0)
    for name in ('k_star_0.10', 'k_star_0.25'):  # zero fresh error: the ratio is undefined, so K* is null, never 0
        assert np.isnan(result['staleness'][name]['value']) and result['staleness'][name]['valid_draws'] == 0
    saved = json.loads((tmp_path/'results.json').read_text())['staleness']
    assert saved['k_star_0.10']['value'] is None and saved['excess']['value'][:2] == [0, None]


def test_delta_grows_with_age_exactly(tmp_path):
    result = analyze.analyze(write(tmp_path, plan=ageing))
    stale = result['staleness']
    assert np.allclose(result['error_by_step']['flux_rad']['value'], .01*(1+.019*np.arange(CHUNK)), atol=1e-6)
    assert np.allclose(stale['delta_rad']['value'], .00019*np.array(AGES), atol=1e-6)  # an off-by-one would shift this
    assert np.allclose(stale['delta_relative']['value'], .019*np.array(AGES), atol=1e-4)
    assert np.allclose(stale['fresh_closer']['value'], 1)
    # Excess(K) = .0095 (K-1) while the curve is linear, so 10% allows K = 11 and 25% allows K = 27.
    assert np.allclose(stale['excess']['value'][:29], .0095*np.arange(29), atol=1e-4)
    assert stale['k_star_0.10']['value'] == 11 and stale['k_star_0.25']['value'] == 27
    assert np.allclose(stale['delta_rad']['ci95'], stale['delta_rad']['value'], atol=1e-6)  # no noise, no width
    assert np.allclose(stale['delta_deg']['value'], np.degrees(.00019*np.array(AGES)), atol=1e-4)
    assert stale['pairs_by_age'].tolist() == [6*2*(9-age//4) for age in AGES] and np.all(stale['episodes_by_age'] == 6)
    assert stale['k_star_0.10']['distribution'] == {11: 1} and stale['k_star_0.10']['unidentified_share'] == 0
    common = result['sensitivity']['common_targets']  # only T = t0+28 and t0+32 have every age
    assert common['pairs_by_age'].tolist() == [6*2*2]*len(AGES) and common['k_star_0.10']['value'] == 11
    assert np.allclose(common['delta_rad']['value'], .00019*np.array(AGES), atol=1e-6)
    offset = result['sensitivity']['step_offset']  # old step a+4 vs fresh step 4: fresh error .01076, age 28 impossible
    assert offset['pairs_by_age'].tolist()[-1] == 0 and np.isnan(offset['delta_rad']['value'][-1])
    assert np.allclose(offset['delta_rad']['value'][:-1], .00019*np.array(AGES[:-1]), atol=1e-6)
    assert np.allclose(offset['delta_relative']['value'][:-1], .00019*np.array(AGES[:-1])/.01076, atol=1e-4)
    assert offset['k_star_0.10']['value'] == 12 and np.isnan(offset['k_star_0.25']['value'])  # 25% never reached by K=25


def sums_for(relative, episodes=3):
    sums = np.zeros((episodes, len(AGES), 4))
    sums[..., 1:3] = 1
    sums[..., 0] = relative
    return sums


def test_missing_age_limits_excess_and_never_gives_zero():
    sums = sums_for(.019*np.array(AGES))
    sums[:, -1] = 0  # no pairs at age 28, as in a split
    result = bootstrap(staleness, sums)
    assert np.allclose(result['excess']['value'][:25], .0095*np.arange(25)) and np.isnan(result['excess']['value'][25:]).all()
    assert result['k_star_0.10']['value'] == 11 and result['k_star_0.10']['valid_draws'] == RESAMPLES
    assert np.isnan(result['k_star_0.25']['value']) and result['k_star_0.25']['unidentified_share'] == 1
    assert np.isnan(result['delta_relative']['value'][-1]) and result['delta_relative']['valid_draws'][-1] == 0
    sums = sums_for(.019*np.array(AGES))
    sums[:, 2] = 0  # a gap at age 12: nothing past step 8 is supported, even though later ages have pairs
    result = bootstrap(staleness, sums)
    assert np.isfinite(result['excess']['value'][:9]).all() and np.isnan(result['excess']['value'][9:]).all()
    assert np.isnan(result['k_star_0.10']['value'])


def test_pairless_episode_does_not_widen_k_star():
    sums = sums_for(.019*np.array(AGES))
    sums[0] = 0  # one of three episodes has no pairs: resamples made only of it are invalid, not K* = 0
    result = bootstrap(staleness, sums)['k_star_0.10']
    assert result['value'] == 11 and result['ci95'].tolist() == [11, 11] and result['distribution'].keys() == {11}
    assert 0 < result['unidentified_share'] < .1 and result['valid_draws'] == round(RESAMPLES*(1-result['unidentified_share']))


def test_clear_errors_without_pairs_or_replicates(tmp_path):
    data = analyze.load(write(tmp_path, plan=noisy))
    lone = {name: values[data['replicate'] == 0] for name, values in data.items()}
    with pytest.raises(ValueError, match='No replicate-1 rows'):
        replicates(lone)
    with pytest.raises(ValueError, match='No plan pairs'):
        pairs({name: values[data['p'] == data['p'][0]] for name, values in data.items()})


def test_k_star_stops_at_first_failure():
    sums = sums_for(np.eye(len(AGES))[0])  # Delta(4) is 100% of the fresh error, later ages 0: Excess is back under 25% by K = 32
    result = bootstrap(staleness, sums)
    assert result['excess']['value'][-1] < .25 and result['k_star_0.25']['value'] == 3


def test_pairs_reject_shared_seeds_and_misaligned_targets(tmp_path):
    data = analyze.load(write(tmp_path, plan=noisy))
    old, fresh, age = pairs(data)
    assert np.all(data['p'][fresh]-data['p'][old] == age) and np.all(data['episode'][old] == data['episode'][fresh])
    with pytest.raises(AssertionError, match='seed'):
        pairs({**data, 'seed': np.zeros_like(data['seed'])})
    shifted = data['human'].copy()
    shifted[fresh[0]] = np.roll(shifted[fresh[0]], 1, axis=0)
    with pytest.raises(AssertionError, match='misaligned'):
        pairs({**data, 'human': shifted})


def test_overlapping_windows_are_not_double_counted(tmp_path):
    write(tmp_path, plan=noisy)
    once = analyze.load(tmp_path)
    table = pq.read_table(tmp_path/'episode-000000.parquet')
    pq.write_table(pa.concat_tables([table, table]), tmp_path/'episode-000000.parquet')
    assert len(analyze.load(tmp_path)['p']) == len(once['p'])
    actions = table['actions'].combine_chunks().to_numpy_ndarray().copy()
    actions[0] += 1  # the same (episode, p, replicate) with a different plan must not be silently dropped
    changed = table.set_column(table.schema.get_field_index('actions'), 'actions', pa.FixedShapeTensorArray.from_numpy_ndarray(actions))
    pq.write_table(pa.concat_tables([table, changed]), tmp_path/'episode-000000.parquet')
    with pytest.raises(ValueError, match='Conflicting duplicates'):
        analyze.load(tmp_path)


def test_bootstrap_resamples_whole_episodes():
    codes = np.repeat(np.arange(4), 50)
    values = np.repeat([1., 2., 3., 4.], 50)[:, None]  # identical within an episode: only episodes carry variance
    sums = totals(codes, 4, np.stack([values, np.ones_like(values)], axis=1))
    result = bootstrap(lambda s: dict(mean=s[..., 0, 0]/s[..., 1, 0]), sums)
    assert result['mean']['value'] == 2.5 and result['mean']['ci95'][1]-result['mean']['ci95'][0] > 1


@pytest.mark.parametrize('tensors', [True, False])
def test_end_to_end(tmp_path, tensors):
    write(tmp_path, plan=noisy, tensors=tensors)
    if tensors:  # the lab split exists only when the collector copied labs.json back
        (tmp_path/'labs.json').write_text(json.dumps({f'episode-{i:06d}': 'AUTOLab' if i % 2 else 'CLVR' for i in range(6)}))
    subprocess.run([sys.executable, str(REPO/'analyze.py'), str(tmp_path)], check=True, cwd=REPO)
    result = json.loads((tmp_path/'results.json').read_text())
    assert (tmp_path/'horizon.png').stat().st_size > 10_000
    assert result['preregistered']['rule'].startswith('Metric: RMS error') and result['bfl']['url'].startswith('https://bfl.ai')
    assert result['n'] == dict(episodes=6, plans=108, second_seed_plans=24, pairs=420)
    assert 'pre-data' in result['preregistered']['changes'].lower() and set(result['sizing']) == {'measured'}
    stale, curve = result['staleness'], result['error_by_step']
    assert len(stale['delta_rad']['value']) == len(AGES) and len(curve['flux_rad']['value']) == CHUNK
    assert stale['delta_relative']['value'][-1] > stale['delta_relative']['value'][0] > 0
    low, high = stale['delta_rad']['ci95']
    assert all(a <= v <= b for a, v, b in zip(low, stale['delta_rad']['value'], high))
    assert 1 <= stale['k_star_0.10']['value'] <= stale['k_star_0.25']['value'] <= CHUNK
    assert curve['flux_rad']['value'][0] < curve['flux_rad']['value'][-1]
    assert np.allclose(np.array(curve['seed_spread_rad']['value'])/curve['flux_rad']['value'], 2**.5, rtol=.35)
    labs = {'lab_AUTOLab', 'lab_CLVR'} if tensors else set()
    assert set(result['splits_descriptive']) == {'moving', 'still', 'near_gripper', 'far_gripper'} | labs
    assert sum(stale['k_star_0.10']['distribution'].values()) + stale['k_star_0.10']['unidentified_share'] == pytest.approx(1)
    assert result['sensitivity']['common_targets']['pairs'] == 6*2*2*len(AGES) and result['sensitivity']['step_offset']['offset'] == 4
    assert sum(result['splits_descriptive'][name]['pairs'] for name in ('moving', 'still')) == 420
    assert result['sizing']['measured'].keys() == {'label', 'latency_s'} and result['sizing']['measured']['latency_s'] == 3.5
    assert len(result['caveats']) == 6 and not any('pi0.5' in text or 'sizing' in text.lower() for text in result['caveats'])
