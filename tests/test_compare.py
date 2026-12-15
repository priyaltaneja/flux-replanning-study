"""pi0.5-shaped synthetic data, the paired bootstrap, and the FLUX regression. No real pi0.5 data is used here."""
import json
import subprocess
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import analyze
import compare
from horizon import RESAMPLES, ages_for, bootstrap, censor, discrete_ci, rule, staleness
from test_horizon import REPO, ageing, noisy, write

PI05 = dict(chunk=15, model='pi05_droid_jointpos_polaris')
FLUX = REPO/'outputs/horizon'


def slope(rate):  # error = .01 rad * (1 + rate k), so Excess(K) = rate (K-1)/2 while the curve is linear
    return lambda human, rng: human + .01*(1+rate*np.arange(len(human)))[:, None]


def both(tmp_path, flux_plan, pi05_plan, **options):
    flux, pi05 = tmp_path/'flux', tmp_path/'pi05'
    flux.mkdir(), pi05.mkdir()
    return write(flux, plan=flux_plan, **options), write(pi05, plan=pi05_plan, **PI05, **options), tmp_path/'out'


def test_pi05_shape_runs_the_flux_method_and_censors_k_star(tmp_path):
    subprocess.run([sys.executable, str(REPO/'analyze.py'), str(write(tmp_path, plan=ageing, **PI05))], check=True, cwd=REPO)
    result = json.loads((tmp_path/'results.json').read_text())
    assert not (tmp_path/'horizon.png').exists() and 'bfl' not in result
    assert result['preregistered']['model'] == PI05['model'] and result['preregistered']['chunk'] == 15
    assert result['preregistered']['rule'] == rule(15) and 'steps 13-14' in rule(15) and 'K in 1..15' in rule(15)
    assert 'steps 13-14 reuse Delta(12)' in result['caveats'][4] and 'ages 4-8.' in result['caveats'][2]
    stale = result['staleness']
    assert stale['age_frames'] == [4, 8, 12] and result['n']['pairs'] == 6*2*(8+7+6)
    assert len(result['error_by_step']['flux_rad']['value']) == 15 and len(stale['excess']['value']) == 15
    assert np.allclose(stale['delta_rad']['value'], .00019*np.array([4, 8, 12]), atol=1e-5)
    assert np.allclose(stale['excess']['value'][:13], .0095*np.arange(13), atol=1e-4)  # linear to step 12, then held
    assert stale['excess']['value'][14] == pytest.approx(.019*(sum(range(13))+24)/15, abs=1e-4) and stale['excess']['value'][14] < .25
    k10, k25 = stale['k_star_0.10'], stale['k_star_0.25']
    assert k10['value'] == 11 and k10['reported'] == '11 [11, 11]' and not k10['censored'] and k10['censored_share'] == 0
    # 25% is never crossed inside 15 steps: a lower bound, and the number 15 appears nowhere
    assert k25['value'] is None and k25['ci95'] == [None, None] and k25['censored'] and k25['censored_share'] == 1
    assert k25['ci95_censored'] == [True, True] and k10['ci95_censored'] == [False, False]
    assert k25['reported'] == '>= 15 [>= 15, >= 15]' and k25['distribution'] == {'>= 15': 1}
    offset = result['sensitivity']['step_offset']  # old step a+4 vs fresh step 4: ages 4 and 8 only
    assert offset['pairs_by_age'][:2] == stale['pairs_by_age'][:2] and offset['pairs_by_age'][2] == 0
    assert offset['delta_rad']['value'][2] is None and offset['excess']['value'][9:] == [None]*6
    assert offset['k_star_0.25']['reported'].startswith('not identified') and not offset['k_star_0.25']['censored']
    assert result['sizing'].keys() == {'note', 'measured'} and result['sizing']['measured'].keys() == {'label', 'latency_s'}


def test_censor_hides_the_chunk_length_only():
    sums = np.zeros((3, 3, 4))
    sums[..., 1:3], sums[..., 0] = 1, .03*np.array(ages_for(15))  # Excess(K) = .015 (K-1): 10% holds to K = 7, 25% to the end
    found = bootstrap(lambda s: staleness(s, chunk=15), sums)
    assert found['k_star_0.10']['value'] == 7 and found['k_star_0.25']['value'] == 15  # the raw rule returns the cap
    shown = censor(found['k_star_0.10'], 15)
    assert shown['reported'] == '7 [7, 7]' and shown['value'] == 7 and not shown['censored'] and shown['distribution'] == {'7': 1}
    hidden = censor(found['k_star_0.25'], 15)
    assert np.isnan(hidden['value']) and np.isnan(hidden['ci95']).all() and hidden['censored'] and hidden['censored_share'] == 1
    assert hidden['reported'] == '>= 15 [>= 15, >= 15]' and hidden['distribution'] == {'>= 15': 1}


def test_identical_plans_give_exactly_zero_paired_difference(tmp_path):
    result = compare.compare(*both(tmp_path, noisy, noisy), expect=None)  # same rng stream: pi0.5's plan is FLUX's first 15 steps
    for block, name in (('C1', 'executed_rad'), ('C2', 'excess'), ('C2', 'delta_rad'), ('C2', 'excess_rad'), ('C3', 'excess')):
        entry, alone = result[block][name]['flux_minus_pi05'], result[block][name]['flux']
        assert np.all(np.nan_to_num(entry['value']) == 0) and np.all(np.nan_to_num(entry['ci95']) == 0)  # paired: no width
        assert np.nanmax(alone['ci95'][1]-alone['ci95'][0]) > 0  # each model alone does vary across resamples
    c2 = result['verdicts']['C2']  # an interval that includes zero is "not resolved", never a claim that the models are equal
    assert c2['verdict'] == 'not resolved' and c2['statement'].startswith('Not resolved') and 'does not show' in c2['statement']
    assert result['verdicts']['C3']['label'] == 'n/a' and not result['completeness_checked']
    assert all(text.startswith('Not resolved') and 'does not show' in text for text in result['verdicts']['C1'].values())
    assert result['n'] == dict(episodes=6, plans=108, second_seed_plans=24, pairs_ages_4_8_12=252, flux_rows_dropped=0,
                               pi05_rows_dropped=0, same_seed_share=1, state_identical=True, max_state_difference=0,
                               flux_steps=32, pi05_model=PI05['model'])


def test_bootstrap_applies_one_resample_to_every_argument():
    first = np.arange(8.)[:, None]
    seen = bootstrap(lambda a, b: dict(gap=(b-a)[..., 0], mean=a[..., 0]), first, first+3)
    assert np.all(seen['gap']['ci95'] == 3*len(first)) and seen['mean']['ci95'][0] < seen['mean']['ci95'][1]


@pytest.mark.parametrize('rate, verdict, key', [(.06, 'pi0.5 goes stale faster over the first 8 steps, on both scales', 'below'),
                                                (.005, 'pi0.5 goes stale slower over the first 8 steps, on both scales', 'above')])
def test_verdict_direction_and_exact_values(tmp_path, rate, verdict, key):
    flux_root, pi05_root, out = both(tmp_path, ageing, slope(rate))
    subprocess.run([sys.executable, str(REPO/'compare.py'), '--synthetic', str(flux_root), str(pi05_root), str(out)], check=True, cwd=REPO)
    result = json.loads((out/'results.json').read_text())
    assert (out/'compare.png').stat().st_size > 10_000
    assert result['preregistered']['decisions']['C2'][key] == result['verdicts']['C2']['statement']
    assert result['verdicts']['C2'] == dict(verdict=verdict, scale='on both scales', D2=key, D2abs=key,
                                            statement=result['verdicts']['C2']['statement'],
                                            scope=result['preregistered']['decisions']['C2']['scope'])
    assert result['verdicts']['C3'] == dict(label='holds against step 4', D3=key)
    c1, c2 = result['C1'], result['C2']
    for index, K in enumerate((4, 8, 15)):  # mean of .01 (1 + r k) over k < K
        assert c1['executed_rad']['flux']['value'][index] == pytest.approx(.01*(1+.019*(K-1)/2), abs=1e-5)
        assert c1['executed_rad']['flux_minus_pi05']['value'][index] == pytest.approx(.01*(.019-rate)*(K-1)/2, abs=1e-5)
    assert c1['flux_full_plan_rad']['value'] == pytest.approx(.01*(1+.019*31/2), abs=1e-5)
    assert np.allclose(c2['excess']['flux']['value'][:13], .0095*np.arange(13), atol=1e-4)
    assert c2['excess']['flux_minus_pi05']['value'][7] == pytest.approx((.019-rate)*3.5, abs=1e-4)
    assert c2['excess_rad']['flux_minus_pi05']['value'][7] == pytest.approx(.01*(.019-rate)*3.5, abs=1e-5)
    assert np.allclose(c2['delta_rad']['pi05']['value'], .01*rate*np.array([4, 8, 12]), atol=1e-5)
    # K*: FLUX cut to 15 steps is censored at 25%, FLUX native reaches 27; pi0.5 at .06 stops at 4 and 9, at .005 never
    assert c2['k_star_0.10']['flux']['value'] == 11 and c2['k_star_0.25']['flux']['reported'].startswith('>= 15')
    assert c2['k_star_0.25']['flux']['value'] is None and c2['k_star_0.25']['flux_native']['value'] == 27
    pi05 = c2['k_star_0.25']['pi05']
    assert (pi05['value'], pi05['censored']) == ((9, False) if rate > .019 else (None, True))
    own = result['sizing']['3_own_k_star_0.25']
    assert (own['K_flux'], own['K_pi05'], own['pi05_censored']) == (27, 9 if rate > .019 else 15, rate < .019)
    h200 = own['by_gpu']['H200']['fp8']
    assert own['flux_advantage_relative_to_setting_1'] == pytest.approx(27/32*15/own['K_pi05'], abs=1e-4)
    assert h200['reading'] == ('FLUX cheaper per second of motion' if h200['flux_advantage'] > 1 else 'pi0.5 cheaper per second of motion')
    assert h200['flux_advantage'] == pytest.approx(46.96/43.81*27/own['K_pi05'], abs=1e-4) and h200['flux_advantage_ci95'] == [h200['flux_advantage']]*2
    assert len(result['C3']['excess']['pi05']['value']) == 15 and result['C3']['excess']['pi05']['value'][9] is None
    assert result['C3']['delta_relative']['pi05']['value'][2] is None and result['C3']['k_star_0.25']['pi05']['value'] is None


def test_sizing_settings_reproduce_bfl_and_the_latency_ratio(tmp_path):
    sizing = compare.compare(*both(tmp_path, noisy, noisy), expect=None)['sizing']
    bfl, default = sizing['1_bfl_setting'], sizing['2_openpi_default']
    assert (bfl['K_flux'], bfl['K_pi05'], default['K_flux'], default['K_pi05']) == (32, 15, 8, 8)
    # exact steps (32/15 s): 2.287 and 1.345; BFL's 2.28 and 1.34 round the horizon to 2.13 s
    assert bfl['by_gpu']['H200']['fp8']['flux_advantage'] == pytest.approx(46.96/43.81*32/15)
    assert bfl['by_gpu']['RTX 6000 Pro']['fp8']['flux_advantage'] == pytest.approx(57.7/91.5*32/15)
    assert round(46.96/43.81*2.13, 2) == 2.28 and round(57.7/91.5*2.13, 2) == 1.34
    assert 1/bfl['by_gpu']['RTX 5090']['bf16']['flux_advantage'] == pytest.approx(2.42, abs=.01)
    assert default['by_gpu']['H200']['fp8']['flux_advantage'] == pytest.approx(46.96/43.81)  # equal K: latency ratio
    assert default['by_gpu']['B200']['bf16']['pi05_compute_s_per_motion_s'] == pytest.approx(.03199/(8/15))


def test_only_shared_plans_are_compared_and_answer_keys_must_match(tmp_path):
    flux_root, pi05_root, out = both(tmp_path, ageing, slope(.06))
    (pi05_root/'episode-000005.parquet').unlink()  # pi0.5 failed on one episode: FLUX loses it too
    with pytest.raises(ValueError, match=r"Incomplete or mismatched.*'episodes': \(5, 160\).*'flux_rows_dropped': \(22, 0\)"):
        compare.compare(flux_root, pi05_root, out)  # the production check refuses a partial collection
    result = compare.compare(flux_root, pi05_root, out, expect=None)
    assert result['n']['episodes'] == 5 and result['n']['flux_rows_dropped'] == 22 and result['n']['pi05_rows_dropped'] == 0
    assert result['C2']['excess']['flux_minus_pi05']['value'][7] == pytest.approx((.019-.06)*3.5, abs=1e-4)
    table = pq.read_table(pi05_root/'episode-000000.parquet')
    human = table['human'].combine_chunks().to_numpy_ndarray()+.01
    pq.write_table(table.set_column(table.schema.get_field_index('human'), 'human', pa.FixedShapeTensorArray.from_numpy_ndarray(human)),
                   pi05_root/'episode-000000.parquet')
    with pytest.raises(ValueError, match='Different answer keys'):
        compare.compare(flux_root, pi05_root, out, expect=None)


@pytest.mark.skipif(not list(FLUX.glob('episode-*.parquet')), reason='FLUX parquet files not present')
def test_flux_results_reproduce_byte_for_byte(tmp_path):
    for path in [*FLUX.glob('episode-*.parquet'), FLUX/'labs.json']:
        (tmp_path/path.name).symlink_to(path)
    analyze.analyze(tmp_path)
    assert (tmp_path/'results.json').read_bytes() == (FLUX/'results.json').read_bytes()
    assert rule(32) == json.loads((FLUX/'results.json').read_text())['preregistered']['rule'] and RESAMPLES == 2000


def profile(base, *relative, jitter=None):
    """Error = base at step 0 and base (1 + relative[i]) at age 4 (i+1), linear between, flat after; optional own noise."""
    def plan(human, rng):
        curve = base+base*np.interp(np.arange(len(human)), 4*np.arange(len(relative)+1), [0, *relative])
        return human + (curve + (jitter.normal(0, 2e-4, len(human)) if jitter else 0))[:, None]
    return plan


FLUX_PROFILE = profile(1/32, .41, .56, .65)  # Excess(8) = 31%; K* = 2 at 10% and 6 at 25%


def run(tmp_path, flux_plan, pi05_plan):
    result = compare.compare(*both(tmp_path, flux_plan, pi05_plan), expect=None)
    return result, result['verdicts']['C2'], result['C2']


@pytest.mark.parametrize('pi05_relative, direction, excess', [((.30, 1.0, 1.2), 'faster', .3375), ((.29, .42, .55), 'slower', .22375)])
def test_d2_sign_says_nothing_about_k_star_or_cost(tmp_path, pi05_relative, direction, excess):
    result, verdict, c2 = run(tmp_path, FLUX_PROFILE, profile(1/32, *pi05_relative))
    assert c2['excess']['flux']['value'][7] == pytest.approx(.31, abs=1e-4) and c2['excess']['pi05']['value'][7] == pytest.approx(excess, abs=1e-4)
    assert verdict['verdict'] == f'pi0.5 goes stale {direction} over the first 8 steps, on both scales'
    # Either way pi0.5 lasts longer at 10% (K* 3 against 2): with "faster" the curves cross, so the sign orders nothing else.
    assert (c2['k_star_0.10']['flux_native']['value'], c2['k_star_0.10']['pi05']['value']) == (2, 3)
    assert c2['k_star_0.10']['flux_minus_pi05']['value'] == -1 and c2['k_star_0.10']['flux_minus_pi05']['status'] == 'exact'
    for text in (verdict['statement'], *(result['preregistered']['decisions']['C2'][key] for key in ('below', 'above', 'unclear'))):
        assert not any(word in text.lower() for word in ('bfl', 'cost', 'claim', 'replan', 'efficien', 'k/32', 'sizing', 'horizon'))
    assert 'implies nothing about cost' in verdict['scope'] and 'curves can cross' in verdict['scope']
    # Cost comes from sizing alone: cutting pi0.5 to 3 steps multiplies FLUX's setting-1 advantage by 15/3, FLUX's cut by 2/32.
    own = result['sizing']['3_own_k_star_0.10']
    assert own['flux_advantage_relative_to_setting_1'] == pytest.approx(2/32*15/3)
    h200 = own['by_gpu']['H200']['fp8']
    assert h200['flux_advantage'] == pytest.approx(46.96/43.81*2/3) and h200['flux_advantage'] > 46.96/43.81*2/15  # not "beyond K/32"
    assert h200['reading'] == 'pi0.5 cheaper per second of motion' and 'sizing table alone' in result['preregistered']['decisions']['efficiency']


def test_equal_radians_is_called_on_the_relative_scale_only(tmp_path):
    seeds = (np.random.default_rng(seed) for seed in (1, 2))  # independent noise, so the radian difference has a real interval
    _, verdict, c2 = run(tmp_path, profile(1/32, .25, .5, .75, jitter=next(seeds)), profile(1/64, .5, 1, 1.5, jitter=next(seeds)))
    gap = c2['excess_rad']['flux_minus_pi05']  # the same added error in rad: about 21.9% of FLUX's fresh error, 43.75% of pi0.5's
    assert abs(gap['value'][7]) < 1e-4 and gap['ci95'][0][7] < 0 < gap['ci95'][1][7] and c2['excess']['flux_minus_pi05']['value'][7] < -.15
    assert verdict['verdict'] == 'pi0.5 goes stale faster over the first 8 steps, relative scale only'
    assert verdict['scale'] == 'relative scale only (D2abs not resolved)' and verdict['D2abs'] == 'unclear'


def test_opposite_scales_call_no_direction(tmp_path):
    result, verdict, _ = run(tmp_path, profile(1/32, .25, .5, .75), profile(1/64, .375, .75, 1.125))
    assert (verdict['D2'], verdict['D2abs']) == ('below', 'above') and verdict['verdict'] == 'scale-dependent: not called either way'
    assert verdict['statement'].startswith('Scale-dependent') and result['verdicts']['C3']['label'] == 'n/a'


def test_undefined_is_not_inconclusive(tmp_path):
    def perfect_fresh(human, rng):  # zero step-0 error: relative Excess is undefined, radians are not
        return human + np.interp(np.arange(len(human)), [0, 4, 8, 12], [0, .01, .02, .03])[:, None]
    _, verdict, c2 = run(tmp_path, FLUX_PROFILE, perfect_fresh)
    assert c2['excess']['pi05']['value'][7] is None or np.isnan(c2['excess']['pi05']['value'][7])
    assert c2['excess_rad']['pi05']['value'][7] == pytest.approx(.01*2.5/8+.01*(1.25+1.5+1.75)/8)  # pairs exist, so radians do
    assert (verdict['D2'], verdict['D2abs']) == ('undefined', 'above') and verdict['verdict'] == 'undefined'
    assert verdict['statement'].startswith('Undefined')


def test_censored_k_star_interval_is_discrete_and_marked():
    assert discrete_ci({14: .025, 15: .975}) == [14, 15] and discrete_ci({14: .0245, 15: .9755}) == [15, 15]
    assert discrete_ci({3: .5, 9: .5}) == [3, 9] and np.isnan(discrete_ci({})).all()
    for draws, low in ((50, '14'), (49, '>= 15')):  # np.percentile would interpolate 50 draws at 14 to 14.975 and print 15
        entry = dict(value=15., ci95=np.array([14.975, 15.]), distribution={14: draws/2000, 15: 1-draws/2000})
        shown = censor(entry, 15)
        assert shown['reported'] == f'>= 15 [{low}, >= 15]' and shown['ci95_censored'].tolist() == [low != '14', True]
        assert np.isnan(shown['value']) and np.isnan(shown['ci95'][1]) and 15 not in np.nan_to_num(shown['ci95'])


def test_k_star_difference_is_a_bound_or_undetermined(tmp_path):
    _, _, c2 = run(tmp_path, slope(.001), slope(.002))  # neither crosses 25% (or 10%) inside 15 steps
    gap = c2['k_star_0.25']['flux_minus_pi05']
    assert np.isnan(gap['value']) and gap['status'].startswith('undetermined') and np.isnan(gap['ci95']).all()
    entry = dict(value=-9., ci95=[-9., -9.], distribution={-9: 1.})
    flux, pi05 = dict(value=6., distribution={6: 1.}), dict(value=15., distribution={15: 1.})
    bound = compare.k_star_difference(entry, flux, pi05)
    assert bound['value'] == -9 and bound['status'].startswith('upper bound') and np.isnan(bound['ci95']).all()
    assert compare.k_star_difference(entry, flux, dict(value=15., distribution={14: 1.}))['ci95'] == [-9, -9]


def test_production_check_needs_identical_state_and_seeds(tmp_path):
    flux_root, pi05_root, out = both(tmp_path, noisy, noisy)
    table = pq.read_table(pi05_root/'episode-000000.parquet')
    state = table['state'].combine_chunks().to_numpy_ndarray()+np.float32(.5)
    pq.write_table(table.set_column(table.schema.get_field_index('state'), 'state', pa.FixedShapeTensorArray.from_numpy_ndarray(state)),
                   pi05_root/'episode-000000.parquet')
    with pytest.raises(ValueError, match=r"'state_identical': \(False, True\)"):
        compare.compare(flux_root, pi05_root, out, expect=dict(state_identical=True, same_seed_share=1))
    assert set(compare.EXPECT) >= {'episodes', 'plans', 'pairs_ages_4_8_12', 'flux_rows_dropped', 'pi05_rows_dropped', 'same_seed_share'}
    assert (compare.EXPECT['episodes'], compare.EXPECT['plans'], compare.EXPECT['pairs_ages_4_8_12']) == (160, 2169, 5061)
