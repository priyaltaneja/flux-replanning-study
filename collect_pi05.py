"""Replay FLUX's exact prediction grid with the openpi PolaRiS joint-position policy."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq

from collect import check_smoke, grid, pending_episodes, save, validate_actions

MODEL = 'pi05_droid_jointpos_polaris'
CHECKPOINT = f'gs://openpi-assets/checkpoints/polaris/{MODEL}'
CHUNK = 15


def reference_rows(path, state, action):
    """Use the original windows and covariates, rejecting misaligned preparation or seeds."""
    keys = ['episode', 'window', 't0', 'p', 'replicate', 'seed', 'motion', 'gripper_change']
    table = pq.read_table(path, columns=keys + ['state', 'human'])
    rows = table.select(keys).to_pylist()
    starts = sorted({row['t0'] for row in rows})
    expected = [(path.stem, window, start, *plan) for window, start in enumerate(starts)
                for plan in grid(path.stem, start)]
    if not rows or [tuple(row[key] for key in keys[:6]) for row in rows] != expected:
        raise ValueError(f'Unexpected prediction grid: {path}')
    frames = np.array([row['p'] for row in rows])
    targets = action[frames[:, None] + np.arange(CHUNK)]
    if not (np.array_equal(state[frames], table['state'].combine_chunks().to_numpy_ndarray()) and
            np.array_equal(targets, table['human'].combine_chunks().to_numpy_ndarray()[:, :CHUNK])):
        raise ValueError(f'State or operator commands differ from FLUX: {path}')
    for row, human in zip(rows, targets, strict=True):
        row.update(state=state[row['p']], human=human, model=MODEL)
    return rows


def observation(row, left, wrist, prompt):
    return {
        'observation/exterior_image_1_left': left[row['p']],
        'observation/wrist_image_left': wrist[row['p']],
        'observation/joint_position': row['state'][:7],
        'observation/gripper_position': row['state'][7:8],
        'prompt': prompt,
    }


def predict(policy, obs, seed, action_dim):
    import jax

    start = perf_counter()
    noise = jax.random.normal(jax.random.key(np.uint32(seed)), (CHUNK, action_dim))
    actions = np.asarray(policy.infer(obs, noise=noise)['actions'], dtype=np.float32)
    latency = perf_counter() - start
    validate_actions(actions, (CHUNK, 8))
    return actions, latency


def collect(policy, action_dim, directory, smoke):
    from flux_action.data.droid.episodes import select_caption, validate_episode

    prompt = select_caption(validate_episode(directory).caption)
    with np.load(directory/'episode.npz') as arrays:
        left, wrist = arrays['left'], arrays['wrist']
        rows = reference_rows(directory.parent/'horizon'/f'{directory.name}.parquet',
                              arrays['state'], arrays['action'])
    if smoke:
        rows = [row for row in rows if row['window'] == 0]
    for row in rows:
        obs = observation(row, left, wrist, prompt)
        row['actions'], row['latency_s'] = predict(policy, obs, row['seed'], action_dim)
        if smoke and row is rows[0]:
            repeated, _ = predict(policy, obs, row['seed'], action_dim)
            if not np.array_equal(row['actions'], repeated):
                raise ValueError('π0.5 predictions changed with the same seed')
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true', help='Check one window without writing any parquet')
    args = parser.parse_args()
    root = Path('outputs')
    names = (root/'episodes.txt').read_text().splitlines()
    reference = root/'horizon'
    out = root/'horizon-pi05'
    if len(set(names)) != 160 or len(names) != 160:
        parser.error('Expected 160 unique episodes')
    if set(names) != {path.stem for path in reference.glob('episode-*.parquet')}:
        parser.error('Complete the matching FLUX collection first')
    pending = ({names[0]: None} if args.smoke else
               pending_episodes(root, out, names, MODEL, reference=reference))
    if not pending:
        return

    import jax
    from openpi.policies.policy_config import create_trained_policy
    from openpi.training.config import get_config

    if jax.default_backend() != 'gpu':
        raise RuntimeError('π0.5 collection requires a GPU')
    config = get_config(MODEL)
    if config.model.action_horizon != CHUNK:
        raise ValueError(f'Expected {CHUNK} actions from {MODEL}')
    policy = create_trained_policy(config, CHECKPOINT, sample_kwargs={'num_steps': 10})
    out.mkdir(exist_ok=True)
    for name, signature in pending.items():
        rows = collect(policy, config.model.action_dim, root/name, args.smoke)
        if args.smoke:
            return check_smoke(rows)
        save(rows, out/f'{name}.parquet', signature)
    print(f'Wrote {len(pending)} episodes to {out}')


if __name__ == '__main__':
    main()
