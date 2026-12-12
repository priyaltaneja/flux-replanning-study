import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import bootstrap
from sklearn.metrics import roc_auc_score

from lag import DELTAS, alpha, deviation, jump

matplotlib.use('Agg')
from matplotlib import pyplot as plt

DETECTORS = ['jump', 'snap', 'surprise']


def scores(path):
    table = pq.read_table(path)
    data = table.drop(['actions']).to_pandas()
    data['actions'] = list(table['actions'].combine_chunks().to_numpy_ndarray())
    for now, group in data.groupby('t'):
        clean = {(row.tau, row.seed): row.actions for row in group.itertuples() if not row.delta}
        base = clean[now, 0]
        floor, floor_rms = deviation(clean[now, 1], base)  # seed 1 vs seed 0 on identical inputs
        for row in group.query('state_time == @now and seed == 0').itertuples():
            peak, rms = deviation(row.actions, base)
            yield dict(episode=row.episode, stratum=row.stratum, delta=row.delta, floor=floor, floor_rms=floor_rms,
                       deviation_inf=peak, deviation_rms=rms, ratio=peak/floor if floor else np.nan,
                       alpha=alpha(row.actions, base, clean[row.tau, 0]), jump=jump(row.actions, row.state),
                       snap=row.snap, surprise=row.surprise)


def detectors(data, resamples):
    blocks = [group[['delta', *DETECTORS]].to_numpy() for _, group in data.groupby('episode')]
    ids = np.arange(len(blocks))

    def statistic(indices):  # resample whole episodes: anchors within one are not independent
        rows = np.concatenate([blocks[index] for index in indices])
        labels = np.repeat(rows[:, :1] != 0, 3, axis=1)
        return roc_auc_score(labels, rows[:, 1:], average=None)

    values = statistic(ids)
    result = dict(zip(DETECTORS, values.tolist()))
    if len(ids) > 1:
        low, high = bootstrap((ids,), statistic, vectorized=False, paired=False, method='percentile',
                              n_resamples=resamples, random_state=0).confidence_interval
        result['ci95'] = dict(zip(DETECTORS, np.stack([low, high], axis=1).tolist()))
    return result


def analyze(root, resamples=2000):
    data = pd.DataFrame(row for path in sorted(root.glob('episode-*.parquet')) for row in scores(path))
    if data.empty:
        raise ValueError('No episode parquets')
    moving = data.query("stratum == 'moving' and delta == 0")
    threshold = moving.floor.quantile(.95)
    summary = data.query('delta != 0').groupby(['delta', 'stratum']).median(numeric_only=True)
    crossing = next((delta for delta in DELTAS if delta > 0 and
                     summary.loc[(delta, 'moving'), 'deviation_inf'] > threshold), None)
    auc = {delta: detectors(data[data.delta.isin([0, delta])], resamples) for delta in DELTAS}
    result = dict(episodes=data.episode.nunique(), moving_floor_p95=threshold, tolerance_frames=crossing,
                  tolerance_ms=round(crossing*1000/15) if crossing else None, auroc=auc,
                  medians=json.loads(summary.reset_index().to_json(orient='records', double_precision=15)))
    (root/'results.json').write_text(json.dumps(result, indent=2, allow_nan=False))
    figure, axis = plt.subplots(figsize=(10, 5), layout='constrained')
    axis.axhline(1, color='grey', linestyle='--')
    for name, series in summary.ratio.unstack().items():
        axis.plot(range(6), series, 'o-', label=name)
    labels = []
    for delta, auroc in auc.items():
        best = max(DETECTORS, key=auroc.get)
        labels.append(f'{delta*1000/15:+.0f}\n{best} {auroc[best]:.2f}')
    axis.set_xticks(range(6), labels)
    axis.set(yscale='log', xlabel='Camera lag (ms) / best detector AUROC', ylabel='Median peak deviation / seed floor')
    axis.legend()
    figure.savefig(root/'lag.png', dpi=180)
    plt.close(figure)


if __name__ == '__main__':
    analyze(Path(sys.argv[1] if len(sys.argv) > 1 else 'outputs/base'))
