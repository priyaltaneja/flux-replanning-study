import numpy as np
import pyarrow.parquet as pq
import pytest

from collect import check_smoke, grid, pending_episodes, save, seed_for, validate_actions, windows


def test_valid_windows():
    assert not windows(100, [(10, 74)])
    assert windows(100, [(10, 75)]) == [10]
    assert windows(500, [(-5, 257), (300, 364), (400, 610)]) == [0, 192, 400]
    assert windows(129, [(0, 129)], 64) == [0, 64]
    with pytest.raises(ValueError):
        windows(129, [(0, 129)], 32)


def test_grid_and_seeds():
    episode = 'episode-000003'
    plans = list(grid(episode, 10))
    assert [(frame, rep) for frame, rep, _ in plans] == (
        [(frame, 0) for frame in range(10, 43, 4)] + [(10, 1), (42, 1)])
    assert seed_for(episode, 10, 0) == 4062316689
    seeds = [seed for index in range(160) for start in windows(500, [(10, 500)])
             for _, _, seed in grid(f'episode-{index:06d}', start)]
    assert len(set(seeds)) == len(seeds)
    assert all(0 <= seed < 2**32 for seed in seeds)


def test_parquet_and_smoke(tmp_path):
    episode = 'episode-000003'
    targets = np.arange(75 * 8, dtype=np.float32).reshape(75, 8)
    rows = []
    for frame, replicate, seed in grid(episode, 10):
        human = targets[frame:frame+32]
        rows.append(dict(episode=episode, window=0, t0=10, p=frame, replicate=replicate, seed=seed,
                         actions=human + replicate, human=human, state=targets[frame], motion=1.,
                         gripper_change=12, latency_s=3.4))
    check_smoke(rows)
    path = tmp_path/f'{episode}.parquet'
    save(rows, path)
    table = pq.read_table(path)
    assert table.column_names == list(rows[0]) and table.num_rows == 11
    for name in ('actions', 'human', 'state'):
        values = table[name].combine_chunks().to_numpy_ndarray()
        assert values.dtype == np.float32
        np.testing.assert_array_equal(values, np.stack([row[name] for row in rows]))
    rows[-1]['actions'] = rows[-1]['human']
    with pytest.raises(ValueError, match='Smoke check'):
        check_smoke(rows)
    with pytest.raises(ValueError, match='no collection metadata'):
        pending_episodes(tmp_path, tmp_path, [episode], 'flux', spacing=192)


@pytest.mark.parametrize('steps', [15, 32])
def test_invalid_predictions(steps):
    actions = np.zeros((steps, 8))
    with pytest.raises(ValueError, match='shape'):
        validate_actions(actions[:, :7], actions.shape)
    actions[-1, 0] = np.nan
    with pytest.raises(ValueError, match='finite'):
        validate_actions(actions, actions.shape)


def test_resume_requires_matching_inputs(tmp_path):
    name = 'episode-000003'
    episode = tmp_path/name
    episode.mkdir()
    manifest = episode/'manifest.json'
    manifest.write_text('{}')
    flux = tmp_path/'horizon'
    flux.mkdir()
    rows = [dict(actions=np.zeros((32, 8)), human=np.zeros((32, 8)), state=np.zeros(8))]
    pending = pending_episodes(tmp_path, flux, [name], 'flux', spacing=192)
    save(rows, flux/f'{name}.parquet', pending[name])
    assert pending_episodes(tmp_path, flux, [name], 'flux', spacing=192) == {}
    for model, spacing in [('flux', 64), ('other', 192)]:
        with pytest.raises(ValueError, match='changed'):
            pending_episodes(tmp_path, flux, [name], model, spacing=spacing)

    replay = tmp_path/'horizon-pi05'
    replay.mkdir()
    pending = pending_episodes(tmp_path, replay, [name], 'pi05', reference=flux)
    save(rows, replay/f'{name}.parquet', pending[name])
    assert pending_episodes(tmp_path, replay, [name], 'pi05', reference=flux) == {}
    (flux/f'{name}.parquet').write_bytes(b'changed')
    with pytest.raises(ValueError, match='changed'):
        pending_episodes(tmp_path, replay, [name], 'pi05', reference=flux)
    manifest.write_text('{"revision": 2}')
    with pytest.raises(ValueError, match='changed'):
        pending_episodes(tmp_path, replay, [name], 'pi05', reference=flux)
