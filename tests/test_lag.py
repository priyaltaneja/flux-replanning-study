import json

import numpy as np

from analyze import analyze
from lag import DELTAS, alpha, anchors, deviation, grid, jump
from run import save


def test_anchors():
    state = np.zeros((550, 8))
    state[100:, 7] = 1
    state[:240, 0] = np.arange(240)
    ranges = [(0, 240), (290, 550)]
    chosen = anchors(state, ranges)
    assert chosen[0] == (100, 'moving')
    assert [label for _, label in chosen] == ['moving']*5 + ['static']*5
    assert all((time < 240) == (label == 'moving') for time, label in chosen)
    assert min(np.diff(sorted(time for time, _ in chosen))) >= 33
    assert all(any(start <= time-30 and time+38 < end for start, end in ranges) for time, _ in chosen)
    assert not anchors(state, [(0, 365)])


def test_grid():
    rows = list(grid(60))
    assert len(rows) == 14
    assert {(tau, time, seed) for tau, time, _, _, seed in rows} == (
        {(60, 60, 0), (60, 60, 1)} | {(60-delta, 60, 0) for delta in DELTAS}
        | {(60-delta, 60-delta, 0) for delta in DELTAS})


def test_metrics():
    base = np.zeros((32, 8))
    shifted = base + 1
    shifted[:, 7] = 20
    assert deviation(base, base) == (0, 0)
    assert deviation(shifted, base) == (1, 1)
    assert alpha(shifted, base, shifted) == 1 and alpha(base, base, shifted) == 0
    assert jump(shifted, base[0]) == 15


def test_pipeline(tmp_path):
    for episode in range(2):
        rows = []
        for now, stratum in [(60, 'moving'), (100, 'static')]:
            for tau, time, delta, kind, seed in grid(now):
                rows.append(dict(episode=episode, t=now, tau=tau, state_time=time, delta=delta, kind=kind,
                                 seed=seed, stratum=stratum, actions=np.full((32, 8), now-tau+seed),
                                 state=np.zeros(8), snap=abs(delta), surprise=episode))
        save(rows, tmp_path/f'episode-{episode}.parquet')
    analyze(tmp_path, resamples=10)
    result = json.loads((tmp_path/'results.json').read_text())
    assert result['tolerance_ms'] == 200 and len(result['medians']) == 12
    assert result['auroc']['6']['ci95']['snap'] == [1, 1]
    assert (tmp_path/'lag.png').stat().st_size > 1000
