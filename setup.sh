#!/usr/bin/env bash
set -eu
export HF_HOME=${HF_HOME:-/workspace/hf}
export HF_TOKEN_PATH=${HF_TOKEN_PATH:-$HOME/.config/flux-lag/hf_token}
test -n "${HF_TOKEN:-}" || test -s "$HF_TOKEN_PATH"
ffmpeg -decoders | grep -i av1
test -d flux-action || git clone https://github.com/black-forest-labs/flux-action.git
git -C flux-action checkout --detach aea7863fbbbda1e282fa7bde2054e290bf09b3f8
(cd flux-action && uv sync --locked --extra encoders --extra data)
source flux-action/.venv/bin/activate
uv pip install --python "$VIRTUAL_ENV/bin/python" 'natten==0.21.6+torch2100cu128' -f https://whl.natten.org/
hf download black-forest-labs/flux-3-action-droid --revision 7305ef6d95de95ca4100c2e117c23ce580307335 \
  --include 'variants/sd/*' --local-dir outputs/droid
hf download black-forest-labs/flux-3-action-base --revision 62878e2925e59b7a89ec14463ce89932624c490d \
  --include 'text_encoder/*' --include 'video_vae.safetensors'
python -u - <<'PY'
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from huggingface_hub import HfApi, hf_hub_download
from flux_action.checkpoints.artifacts import sha256
from flux_action.data.droid.episodes import prepare_episode
from flux_action.data.droid.index import build_manifest, build_rows, open_rows
from flux_action.data.droid.video import decode_window
from flux_action.data.schema import EpisodeMetadata
from collect import windows

root = Path('outputs/source')
lock = json.loads(Path('flux-action/configs/droid/public_sample.lock.json').read_text())
dataset = dict(repo_id=lock['dataset_id'], revision=lock['dataset_revision'], repo_type='dataset')
extra = [f'success/data/chunk-000/file-{index:03}.parquet' for index in (9, 12, 13)]
for camera, shards in [('exterior_image_1_left', (1, 197, 242, 252)),
                       ('exterior_image_2_left', (1, 181, 228, 238)), ('wrist_image_left', (87, 110, 116))]:
    extra.extend(f'success/videos/observation.image.{camera}/chunk-000/file-{index:03}.mp4' for index in shards)
for entry in HfApi().get_paths_info(paths=extra, **dataset):
    lock['files'][entry.path] = entry.lfs.sha256
if missing := set(extra) - lock['files'].keys():
    raise ValueError(f'Missing checksums for {sorted(missing)}')

def download(name):
    source = dict(repo_id=lock['filter_repo_id'], revision=lock['filter_revision']) if name == lock['filter_file'] else dataset
    path = hf_hub_download(filename=name, local_dir=root, **source)
    if sha256(Path(path)) != lock['files'][name]:
        raise ValueError(f'Checksum mismatch: {name}')

with ThreadPoolExecutor(4) as pool:
    list(pool.map(download, lock['files']))
Path('outputs/horizon.lock.json').write_text(json.dumps(lock, indent=2))
manifest = build_manifest(root, root/lock['filter_file'], revision=dataset['revision'], only_available=True)
labs = {name: [] for name in ('AUTOLab', 'CLVR', 'GuptaLab', 'ILIAD')}
limit = int(os.environ.get('PER_LAB', 40))
for item in sorted(manifest['episodes'], key=lambda row: row['episode_index']):
    lab = labs[item['episode_id'].split('/')[0]]
    files = [item['data_file'], *(video['file'] for video in item['videos'].values())]
    if len(lab) < limit and set(files) <= lock['files'].keys() and windows(item['n_frames'], item['valid_ranges']):
        lab.append(item)
if limit < 1 or any(len(group) != limit for group in labs.values()):
    raise ValueError(f'Could not select {limit} episodes per lab')
selected = manifest['episodes'] = [item for group in zip(*labs.values()) for item in group]
print('Selected', len(selected), 'episodes;', sum(len(windows(row['n_frames'], row['valid_ranges'])) for row in selected), 'windows')
row_path = Path('outputs/rows.npy')
if rejected := build_rows(root, manifest, row_path)['rejected']:
    raise ValueError(f'Rejected DROID rows: {rejected}')
rows = open_rows(row_path, manifest['total_frames'])

def prepare(item):
    dest = Path('outputs')/f"episode-{item['episode_index']:06d}"
    reused = (dest/'manifest.json').exists()
    if not reused:
        count, first = item['n_frames'], item['from_index']
        meta = EpisodeMetadata(item['episode_id'], f"{dataset['repo_id']}@{dataset['revision']}", 'success/train',
                               count, item['valid_ranges'], item['caption'])
        images = {cam: decode_window(root/video['file'], video['first_frame'], count) for cam, video in item['videos'].items()}
        with TemporaryDirectory(dir='outputs') as temp:
            folder = Path(temp)
            (folder/'metadata.json').write_text(json.dumps(meta.to_dict()))
            np.savez(folder/'episode.npz', state=rows[first:first+count, :8], action=rows[first:first+count, 8:],
                     timestamps=(np.arange(count, dtype=np.float32)/15).astype(np.float64), **images)
            prepare_episode(folder/'metadata.json', folder/'episode.npz', dest)
    return dest.name, reused

with ThreadPoolExecutor(3) as pool:
    names, reused = zip(*pool.map(prepare, selected))
print(f'Prepared {len(names) - sum(reused)} episodes, reused {sum(reused)}')
Path('outputs/episodes.txt').write_text('\n'.join(names) + '\n')
lab_map = {name: item['episode_id'].split('/')[0] for name, item in zip(names, selected, strict=True)}
Path('outputs/horizon').mkdir(exist_ok=True)
Path('outputs/horizon/labs.json').write_text(json.dumps(lab_map, indent=2) + '\n')
PY
