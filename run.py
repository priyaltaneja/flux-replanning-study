import argparse
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from lag import anchors, deviation, grid


def save(rows, path):
    actions = np.stack([row.pop('actions') for row in rows]).astype('float32')
    table = pa.Table.from_pylist(rows).append_column('actions', pa.FixedShapeTensorArray.from_numpy_ndarray(actions))
    temp = path.with_suffix('.tmp')
    pq.write_table(table, temp)
    temp.replace(path)


def predict(policy, batch, seed):
    import torch
    from flux_action.inference import sampling

    policy.config.inference_seed = seed
    sampler = {'cosmos_unipc': 'cosmos_unipc_order2', 'euler': 'euler'}[policy.config.sampler]
    captured = {}

    def tap(function, key):  # keep the latents the policy computes anyway; no extra model call
        def wrapper(*args, **kwargs):
            result = function(*args, **kwargs)
            captured[key] = result[key].transpose(1, 2).reshape(1, 96, -1, 17, 20)
            return result
        return wrapper

    with patch.object(policy, '_encode_observation', tap(policy._encode_observation, 'x_video_cond')), \
         patch.object(sampling, sampler, tap(getattr(sampling, sampler), 'x_video')):
        torch.cuda.synchronize()
        start = perf_counter()
        actions = policy.predict_action_chunk(batch)[0].float().cpu().numpy()
        latency = perf_counter()-start
    video = torch.cat([captured['x_video_cond'], captured['x_video']], dim=2).float()
    assert actions.shape == (32, 8) and video.shape == (1, 96, 9, 17, 20)
    return actions, video, latency


def experiment(policy, directory, meta, selected, state, images, args):
    import torch
    import imageio.v2 as imageio
    from flux_action.data.droid.episodes import select_caption

    rows = []
    for now, stratum in selected:
        targets, clips = {}, {}
        for tau, state_time, delta, kind, seed in grid(now):
            if args.clips and (seed or state_time != now or delta not in (0, 6, 30)):
                continue
            batch = {key: frames[:, tau].cuda() for key, frames in images.items()}
            batch.update(state=torch.from_numpy(state[state_time:state_time+1]).cuda(), task=[select_caption(meta.caption)])
            actions, video, latency = predict(policy, batch, seed)
            if args.clips:
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    rgb = policy.video_vae.decode(video.bfloat16())[0, :, :, :540]
                clips[delta] = ((rgb.float()+1)*127.5).byte().permute(1, 2, 3, 0).cpu().numpy()
                continue
            if args.smoke and not delta and tau == now and not seed:
                assert np.array_equal(actions, predict(policy, batch, seed)[0])
            key = tau, kind == 'frozen'
            if key not in targets:  # what the camera delivers over the predicted horizon
                window = {name: frames[:, tau:tau+33] for name, frames in images.items()}
                cams = policy._cameras(window)
                if kind == 'frozen':  # a frozen stream keeps delivering the same frame
                    cams = cams[:, :, :1].expand_as(cams)
                targets[key] = policy._encode_windows(cams, [0], policy.device, [None])[:, :, 1:].float()
            rows.append(dict(episode=directory.name, t=now, tau=tau, state_time=state_time, delta=delta,
                             kind=kind, stratum=stratum, seed=seed, actions=actions, state=state[state_time],
                             snap=(video[:, :, 1]-video[:, :, 0]).square().mean().item(), latency_s=latency,
                             surprise=(video[:, :, 1:]-targets[key]).square().mean().item()))
        if clips:
            frames = np.concatenate([clips[offset] for offset in (0, 6, 30)], axis=2)
            imageio.mimwrite(args.out/f'{directory.name}-{now}.mp4', frames, fps=15, codec='libx264', macro_block_size=1)
        if args.smoke:
            clean, reseeded = [row['actions'] for row in rows if row['tau'] == now]
            floor = deviation(reseeded, clean)[0]
            lag = deviation(next(row['actions'] for row in rows if row['delta'] == 1), clean)[0]
            print('median seconds', np.median([row['latency_s'] for row in rows]), 'peak GB',
                  torch.cuda.max_memory_allocated()/1e9, 'floor / static 67ms (rad)', floor, lag)
            assert floor > 0 and lag <= 2*floor
    return rows


def main():
    import torch
    from flux_action.policy import FluxActionPolicy
    from flux_action.data.droid.episodes import validate_episode

    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--smoke', action='store_true')
    mode.add_argument('--clips', type=int)
    parser.add_argument('--episodes', type=int, default=16)
    parser.add_argument('--variant', choices=['base', 'gd', 'sd'], default='base',
                        help='BFL package: base (4 steps + guidance), gd (guidance-distilled), sd (1 step)')
    args = parser.parse_args()
    if args.episodes < 1 or (args.clips is not None and args.clips < 1):
        parser.error('Counts must be positive')
    directories = sorted(path.parent for path in Path('outputs').glob('episode-*/manifest.json'))
    if not directories:
        parser.error('No prepared episodes; run bash setup.sh first')
    args.out = Path('outputs')/args.variant
    args.out.mkdir(exist_ok=True)
    subfolder = None if args.variant == 'base' else f'variants/{args.variant}'
    policy = FluxActionPolicy.from_pretrained('outputs/droid', subfolder=subfolder, device='cuda')
    if not policy.prepare_inference(compile=False):
        raise RuntimeError('Prepared backend unavailable')
    print('Sampler:', policy.config.sampler)
    for directory in directories:
        with np.load(directory/'episode.npz') as arrays:
            state = arrays['state'].astype('float32')
            selected = anchors(state, json.loads((directory/'metadata.json').read_text())['valid_ranges'])
            if not selected:
                continue
            path = args.out/f'{directory.name}.parquet'
            if args.smoke or args.clips or not path.exists():
                meta = validate_episode(directory)
                if args.smoke:
                    selected = selected[5:6]
                elif args.clips:
                    selected = selected[1:5][:args.clips]
                images = {f'images.{cam}': torch.from_numpy(arrays[cam]).permute(0, 3, 1, 2)[None]
                          for cam in meta.camera_order}
                with torch.no_grad():
                    rows = experiment(policy, directory, meta, selected, state, images, args)
                del images
                if args.smoke:
                    return
                if args.clips:
                    args.clips -= len(selected)
                    if not args.clips:
                        return
                else:
                    save(rows, path)
                    print(path, flush=True)
        args.episodes -= 1
        if not args.episodes:
            break
    if args.smoke or args.clips:
        raise RuntimeError('Insufficient eligible anchors')
    if args.episodes:
        print(f'Pinned sample short by {args.episodes} eligible episodes')


if __name__ == '__main__':
    main()
