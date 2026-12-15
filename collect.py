import argparse
from hashlib import blake2s
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def windows(n_frames, valid_ranges, spacing=192):
    """BFL needs 33 valid frames even for the last plan, starting at t0 + 32."""
    if spacing < 64:
        raise ValueError('Windows must not overlap in target time')
    return [start for first, end in valid_ranges
            for start in range(max(0, first), min(n_frames, end) - 64, spacing)]


def seed_for(episode, frame, replicate):
    key = f'{episode}:{frame}:{replicate}'.encode()
    return int.from_bytes(blake2s(key, digest_size=4).digest(), 'big')


def grid(episode, t0):
    for replicate, stride in enumerate((4, 32)):
        for frame in range(t0, t0 + 33, stride):
            yield frame, replicate, seed_for(episode, frame, replicate)


def pending_episodes(root, out, names, model, *, spacing=None, reference=None):
    """Resume only results produced with the same inputs and collection settings."""
    pending = {}
    for name in names:
        path = out/f'{name}.parquet'
        exists = path.exists()
        metadata = pq.read_schema(path).metadata if exists else None
        if exists and b'collection' not in (metadata or {}):
            raise ValueError(f'{path} has no collection metadata. Use a fresh directory for new predictions.')
        digest = blake2s(f'{model}:{spacing}:{name}'.encode())
        digest.update((root/name/'manifest.json').read_bytes())
        if reference is not None:
            digest.update((reference/path.name).read_bytes())
        signature = digest.hexdigest().encode()
        if not exists:
            pending[name] = signature
        elif metadata[b'collection'] != signature:
            raise ValueError(f'Collection settings or inputs changed for {path}. Use a fresh directory.')
    print(f'{model}: {len(pending)} episodes pending, {len(names) - len(pending)} already collected')
    return pending


def save(rows, path, signature=None):
    columns = {name: [row[name] for row in rows] for name in rows[0]}
    for name in ('actions', 'human', 'state'):
        values = np.asarray(columns[name], dtype=np.float32)
        columns[name] = pa.FixedShapeTensorArray.from_numpy_ndarray(values)
    temp = path.with_suffix('.tmp')
    metadata = {b'collection': signature} if signature else None
    pq.write_table(pa.table(columns, metadata=metadata), temp)
    temp.replace(path)


def validate_actions(actions, shape):
    if actions.shape != shape or not np.isfinite(actions).all():
        raise ValueError(f'Expected finite actions of shape {shape}, got {actions.shape}')


def predict(policy, batch, seed):
    import torch

    policy.config.inference_seed = seed
    torch.cuda.synchronize()
    start = perf_counter()
    result = policy.predict_action_chunk(batch)
    torch.cuda.synchronize()
    latency = perf_counter() - start
    actions = result.float().cpu().numpy()
    validate_actions(actions, (1, 32, 8))
    return actions[0], latency


def check_smoke(rows):
    main = rows[:9]
    spreads = [np.linalg.norm(first['actions'] - second['actions'])
               for first, second in zip((main[0], main[-1]), rows[9:], strict=True)]
    errors = [row['actions'][0, :7] - row['human'][0, :7] for row in main]
    held = [row['state'][:7] - row['human'][-1, :7] for row in main]
    model, baseline = (np.sqrt(np.mean(np.square(diff))) for diff in (errors, held))
    if not (min(spreads) > 0 and model < baseline / 2):
        raise ValueError(f'Smoke check failed: reseed L2 {min(spreads)}, model {model}, hold {baseline}')
    print(f'Same seed identical; min reseed L2 {min(spreads):.6f}; joint RMSE (rad): '
          f'model[0] {model:.6f}, hold[-1] {baseline:.6f}; '
          f'median {np.median([row["latency_s"] for row in rows]):.3f} s')


def collect(policy, directory, spacing, smoke):
    import torch
    from flux_action.data.droid.episodes import select_caption, validate_episode

    meta = validate_episode(directory)
    starts = windows(meta.n_frames, meta.valid_ranges, spacing)
    with np.load(directory/'episode.npz') as arrays:
        state, action = arrays['state'].astype('float32'), arrays['action'].astype('float32')
        images = {f'images.{cam}': torch.from_numpy(arrays[cam]).permute(0, 3, 1, 2)
                  for cam in meta.camera_order}
    transitions = np.flatnonzero(np.diff(state[:, 7] >= .5)) + 1
    rows = []
    for window, t0 in enumerate(starts[:1] if smoke else starts):
        for frame, replicate, seed in grid(directory.name, t0):
            batch = {key: frames[frame:frame+1].cuda() for key, frames in images.items()}
            batch.update(state=torch.from_numpy(state[frame:frame+1]).cuda(), task=[select_caption(meta.caption)])
            actions, latency = predict(policy, batch, seed)
            if smoke and not rows and not np.array_equal(actions, predict(policy, batch, seed)[0]):
                raise ValueError('FLUX predictions changed with the same seed')
            human = action[frame:frame+32]
            validate_actions(human, (32, 8))
            if state[frame].shape != (8,) or not np.isfinite(state[frame]).all():
                raise ValueError(f'Invalid state at frame {frame} in {directory}')
            before, after = max(0, frame-6), min(len(state)-1, frame+6)
            rows.append(dict(episode=directory.name, window=window, t0=t0, p=frame, replicate=replicate,
                             seed=seed, actions=actions, human=human, state=state[frame],
                             motion=float(np.linalg.norm(state[after, :7] - state[before, :7])),
                             gripper_change=int(np.abs(transitions - frame).min(initial=10**9)), latency_s=latency))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--spacing', type=int, default=192)
    parser.add_argument('--episodes', type=int)
    args = parser.parse_args()
    root = Path('outputs')
    directories = (root/'episodes.txt').read_text().splitlines()[:args.episodes]
    if not directories or args.spacing < 64 or (args.episodes is not None and args.episodes < 1):
        parser.error('Need eligible episodes and spacing >= 64')
    out = root/'horizon'
    out.mkdir(exist_ok=True)
    pending = ({directories[0]: None} if args.smoke else
               pending_episodes(root, out, directories, 'flux-3-action-droid/sd', spacing=args.spacing))
    if not pending:
        return

    import torch
    from flux_action.policy import FluxActionPolicy

    policy = FluxActionPolicy.from_pretrained('outputs/droid', subfolder='variants/sd', device='cuda')
    if not policy.prepare_inference(compile=False):
        raise RuntimeError('Prepared backend unavailable')
    with torch.no_grad():
        for name, signature in pending.items():
            rows = collect(policy, root/name, args.spacing, args.smoke)
            if args.smoke:
                return check_smoke(rows)
            save(rows, out/f'{name}.parquet', signature)
    print(f'Wrote {len(pending)} episodes to {out}')


if __name__ == '__main__':
    main()
