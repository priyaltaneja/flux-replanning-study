from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

from collect import grid, save
from collect_pi05 import CHUNK, MODEL, check_smoke, observation, reference_rows


def test_published_episodes_match_exactly():
    root = Path(__file__).resolve().parents[1]/'outputs'
    episodes = (root/'episodes.txt').read_text().splitlines()
    assert len(set(episodes)) == len(episodes) == 160
    for run in ('horizon', 'horizon-pi05'):
        assert {path.stem for path in (root/run).glob('episode-*.parquet')} == set(episodes)

    keys = ['episode', 'window', 't0', 'p', 'replicate', 'seed']
    total = 0
    for episode in episodes:
        flux = pq.read_table(root/'horizon'/f'{episode}.parquet')
        pi05 = pq.read_table(root/'horizon-pi05'/f'{episode}.parquet')
        assert set(pi05['model'].to_pylist()) == {MODEL}
        assert set(flux['episode'].to_pylist()) == {episode}
        assert flux.select(keys).equals(pi05.select(keys)), episode
        for column in ('state', 'human'):
            reference = flux[column].combine_chunks().to_numpy_ndarray()
            actual = pi05[column].combine_chunks().to_numpy_ndarray()
            np.testing.assert_array_equal(actual, reference[:, :CHUNK] if column == 'human' else reference,
                                          err_msg=f'{episode} {column}')
        total += flux.num_rows
    assert total == 2651


def test_reference_grid_and_inputs(tmp_path):
    path = tmp_path/'episode-000003.parquet'
    state = np.arange(300 * 8, dtype=np.float32).reshape(300, 8)
    action = state + 0.5
    rows = [dict(episode=path.stem, window=window, t0=start, p=frame, replicate=rep, seed=seed,
                 actions=action[frame:frame+32] + 1, human=action[frame:frame+32], state=state[frame],
                 motion=0.25, gripper_change=5, latency_s=1.0)
            for window, start in enumerate((10, 202)) for frame, rep, seed in grid(path.stem, start)]
    save(rows, path)
    replay = reference_rows(path, state, action)
    assert len(replay) == 22
    for original, row in zip(rows, replay, strict=True):
        assert row['model'] == MODEL and 'actions' not in row
        assert row['seed'] == original['seed']
        np.testing.assert_array_equal(row['human'], original['human'][:15])
        np.testing.assert_array_equal(row['state'], original['state'])
        row.update(actions=row['human'] + row['replicate'], latency_s=0.1)
    left = np.arange(len(state))
    obs = observation(replay[12], left, left + 300, 'pick up the cup')
    assert obs['observation/exterior_image_1_left'] == 206 and obs['observation/wrist_image_left'] == 506
    np.testing.assert_array_equal(obs['observation/joint_position'], state[206, :7])
    np.testing.assert_array_equal(obs['observation/gripper_position'], state[206, 7:8])
    assert obs['prompt'] == 'pick up the cup'
    check_smoke(replay[:11])
    dest = tmp_path/'replayed.parquet'
    save(replay, dest)
    assert pq.read_table(dest)['actions'].combine_chunks().to_numpy_ndarray().shape == (22, 15, 8)
    with pytest.raises(ValueError, match='differ'):
        reference_rows(path, state, np.roll(action, 1, axis=0))
    with pytest.raises(ValueError, match='differ'):
        reference_rows(path, state + 1, action)
    rows[-1]['seed'] += 1
    save(rows, path)
    with pytest.raises(ValueError, match='grid'):
        reference_rows(path, state, action)
