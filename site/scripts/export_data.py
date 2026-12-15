"""Build the React study data from saved replay results and BFL's published figures."""
import json
import re
from collections import Counter
from pathlib import Path

SITE = Path(__file__).resolve().parents[1]
RESULTS = SITE.parent / 'outputs'
OUT = SITE / 'src/data/site.json'
GRID_FRAMES = 192
GPUS = ['H200', 'B200', 'RTX 6000 Pro', 'RTX 5090']


def read_results(name):
    return json.loads((RESULTS / name / 'results.json').read_text())


def series(flux, pi, limit=None):
    data = {}
    for prefix, result in [('flux', flux), ('pi', pi)]:
        lower, upper = result['ci95']
        for suffix, values in [('', result['value']), ('Lo', lower), ('Hi', upper)]:
            points = values[:limit]
            while points and points[-1] is None:
                points.pop()
            data[prefix + suffix] = points
    return data


def interval(result):
    lower, upper = result.get('ci95') or (None, None)
    return dict(v=result['value'], lo=lower, hi=upper)


def advantage(setting, gpu):
    return setting['by_gpu'][gpu]['fp8']['flux_advantage']


def cutoff(excess, tolerance):
    return next((index for index, value in enumerate(excess) if value > tolerance + 1e-12), len(excess))


def percent(value):
    return f'{round(value * 100)}%'


if not __debug__:
    raise RuntimeError('Run the exporter with assertions enabled')

C = read_results('compare')
H = read_results('horizon')
P = read_results('horizon-pi05')
rules = C['preregistered']
counts = C['n']
hz = rules['hz']
flux_steps, pi_steps = counts['flux_steps'], rules['shared_steps']
labs = Counter(json.loads((RESULTS / 'horizon/labs.json').read_text()).values())
names = sorted(labs)
assert len(set(labs.values())) == 1 and sum(labs.values()) == counts['episodes']
assert rules['K'][1] == rules['ages_frames'][1] == 8

assert C['C1']['by_step_rad']['flux']['value'] == H['error_by_step']['flux_rad']['value'][:15]
assert C['C1']['by_step_rad']['pi05']['value'] == P['error_by_step']['flux_rad']['value']
assert C['C1']['hold_by_step_rad']['value'] == H['error_by_step']['hold_rad']['value'][:15]
assert C['C2']['excess']['flux']['value'][:13] == H['staleness']['excess']['value'][:13]
assert C['C2']['excess']['pi05']['value'] == P['staleness']['excess']['value']
assert C['C3']['excess']['flux']['value'][:9] == H['sensitivity']['step_offset']['excess']['value'][:9]
assert C['completeness_checked'] is True and C['n']['state_identical'] is True
assert all(p < h for p, h in zip(P['error_by_step']['flux_rad']['value'], H['error_by_step']['hold_rad']['value']))
assert all(f < h for f, h in zip(H['error_by_step']['flux_rad']['value'], H['error_by_step']['hold_rad']['value']))
assert all(f < p for f, p in zip(H['error_by_step']['flux_rad']['value'], P['error_by_step']['flux_rad']['value']))

c1, c2, c3 = C['C1'], C['C2'], C['C3']
offset = H['sensitivity']['step_offset']
native_steps = sum(value is not None for value in offset['excess']['value'])
shared_steps = sum(value is not None for value in c3['excess']['flux']['value'])
assert offset['excess']['value'][native_steps - 1] < rules['tolerances'][1]
ks = {
    'f_s10': c2['k_star_0.10']['flux'], 'p_s10': c2['k_star_0.10']['pi05'],
    'f_s25': c2['k_star_0.25']['flux'], 'p_s25': c2['k_star_0.25']['pi05'],
    'p_o10': c3['k_star_0.10']['pi05'], 'p_o25': c3['k_star_0.25']['pi05'],
    'f_o10': H['sensitivity']['step_offset']['k_star_0.10'], 'f_o25': H['sensitivity']['step_offset']['k_star_0.25'],
}
assert c3['k_star_0.10']['flux']['value'] is None and c3['k_star_0.25']['flux']['value'] is None
assert ks['f_o25']['value'] is None

bfl = C['bfl']
claim = re.search(r'([\d.]+)x through ([\d.]+)x', bfl['claim'])
execution = re.search(r'total of (\d+) steps computed in (\d+) policy calls: ([\d.]+) steps per call', bfl['executed'])
latency = {gpu: dict(flux=bfl['flux_1step_ms'][gpu]['fp8'], pi=bfl['pi05_bf16_ms'][gpu]) for gpu in GPUS}
h200 = latency['H200']
settings = C['sizing']
full = settings['1_bfl_setting']
default = settings['2_openpi_default']
strict = settings['3_own_k_star_0.10']
loose = settings['3_own_k_star_0.25']
for tolerance, setting in [(0.10, strict), (0.25, loose)]:
    for model in ('flux', 'pi05'):
        expected = c2[f'k_star_{tolerance:.2f}'][model]['value']
        assert cutoff(c2['excess'][model]['value'], tolerance) == expected == setting[f'K_{model}']
    ratio = h200['pi'] * setting['K_flux'] / (h200['flux'] * setting['K_pi05'])
    assert abs(ratio - advantage(setting, 'H200')) < 1e-3

accuracy = series(H['error_by_step']['flux_rad'], c1['by_step_rad']['pi05'])
executed = series(c1['executed_rad']['flux'], c1['executed_rad']['pi05'])
excess = series(c2['excess']['flux'], c2['excess']['pi05'])
ahead = series(offset['excess'], c3['excess']['pi05'], pi_steps)
delta = dict(ages=rules['ages_frames'], flux=c2['delta_rad']['flux']['value'], pi=c2['delta_rad']['pi05']['value'])
seed = dict(flux=H['error_by_step']['seed_spread_rad']['value'], pi=P['error_by_step']['seed_spread_rad']['value'])

values = dict(
    n_ep=f"{counts['episodes']:,}", n_plans=f"{counts['plans']:,}", n_second=f"{counts['second_seed_plans']:,}",
    n_pairs=f"{counts['pairs_ages_4_8_12']:,}", n_pairs_flux_native=f"{H['n']['pairs']:,}",
    n_labs=str(len(labs)), per_lab=str(labs[names[0]]), lab_names=', '.join(names[:-1]) + ' and ' + names[-1],
    resamples=f"{rules['resamples']:,}", flux_steps=str(flux_steps), pi_steps=str(pi_steps),
    flux_s=f'{flux_steps / hz:.2f}', pi_s=f"{bfl['pi05_chunk_s']:.1f}", hz=str(hz), pi_model=counts['pi05_model'],
    tol_strict=percent(rules['tolerances'][0]), tol_loose=percent(rules['tolerances'][1]),
    offset=str(rules['step_offset']), grid_frames=str(GRID_FRAMES), grid_s=f'{GRID_FRAMES / hz:.1f}',
    claim_lo=claim[1], claim_hi=claim[2], bfl_steps=f'{int(execution[1]):,}', bfl_calls=f'{int(execution[2]):,}',
    bfl_exec=execution[3], lat_f=f"{h200['flux']:.2f}", lat_p=f"{h200['pi']:.2f}",
    exact_lo=f"{advantage(full, 'RTX 6000 Pro'):.2f}", exact_hi=f"{advantage(full, 'H200'):.2f}",
    keep_b=percent(loose['flux_advantage_relative_to_setting_1']), openpi_k=str(default['K_pi05']),
    f_e31=f"{accuracy['flux'][-1]:.3f}", f_ex32=percent(H['staleness']['excess']['value'][-1]),
    p_ex15=percent(excess['pi'][-1]), off_native_k=str(native_steps),
    k_f_s10=f"{strict['K_flux']:g}", k_f_s25=f"{loose['K_flux']:g}", k_p_s25=f"{loose['K_pi05']:g}",
    k_f_s25_s=f"{loose['K_flux'] / hz:.2f}", k_p_s25_s=f"{loose['K_pi05'] / hz:.2f}",
    rl_pi='28.0', rl_sd='37.92', passes_p='10', passes_f='1', passes_f4='4',  # BFL Tables 1, 4 and 5
)
for model, key in [('flux', 'f'), ('pi', 'p')]:
    for step in (0, 14):
        values[f'{key}_e{step}'] = f'{accuracy[model][step]:.3f}'
        values[f'{key}_seed{step}'] = f'{seed[model][step]:.3f}'
    values[f'{key}_x8'] = f'{executed[model][1]:.3f}'
    values[f'{key}_d8'] = f"{delta[model][1]:+.3f}"
    values[f'{key}_ex8'] = percent(excess[model][7])
    values[f'{key}_ex8o'] = percent(ahead[model][7])

sizing = {}
for key, setting in [('s1', full), ('s2', default), ('s3a', strict), ('s3b', loose)]:
    sizing[key] = dict(
        K_flux=setting['K_flux'], K_pi=setting['K_pi05'],
        adv={gpu: advantage(setting, gpu) for gpu in GPUS},
        ci={gpu: setting['by_gpu'][gpu]['fp8'].get('flux_advantage_ci95') for gpu in GPUS},
    )
    if key != 's2':
        for gpu, label in [('H200', 'h200'), ('B200', 'b200'), ('RTX 6000 Pro', 'r6000')]:
            values[f'{key}_{label}'] = f'{advantage(setting, gpu):.2f}×'

data = dict(
    hz=hz, c1=accuracy, c2=excess, c3=dict(ahead, h2h=shared_steps),
    eff=dict(gpus=GPUS, tier=['datacenter', 'datacenter', 'workstation', 'consumer']),
    ks={key: interval(result) for key, result in ks.items()},
    exec=dict(executed, K=rules['K'], full=interval(c1['flux_full_plan_rad'])),
    delta=delta, seed=seed, fsteps=flux_steps, psteps=pi_steps, openpi_k=default['K_pi05'],
    lat=latency, lat_bf16={gpu: bfl['flux_1step_ms'][gpu]['bf16'] for gpu in GPUS}, sizing=sizing,
)
OUT.write_text(json.dumps(dict(v=values, d=data), ensure_ascii=False, separators=(',', ':')))
