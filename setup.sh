#!/usr/bin/env bash
set -eu
: "${HF_TOKEN:?Set HF_TOKEN for the gated DROID and base models}"
export HF_HOME=${HF_HOME:-/workspace/hf}
ffmpeg -decoders | grep -i av1
test -d flux-action || git clone https://github.com/black-forest-labs/flux-action.git
git -C flux-action checkout --detach aea7863fbbbda1e282fa7bde2054e290bf09b3f8
(cd flux-action && uv sync --locked --extra encoders --extra data)
source flux-action/.venv/bin/activate
uv pip install --python "$VIRTUAL_ENV/bin/python" 'natten==0.21.6+torch2100cu128' -f https://whl.natten.org/
uv pip install --python "$VIRTUAL_ENV/bin/python" scipy scikit-learn pandas matplotlib 'imageio[ffmpeg]' pytest
hf download black-forest-labs/flux-3-action-droid --exclude 'variants/*' --local-dir outputs/droid
lock=flux-action/configs/droid/public_sample.lock.json
root=outputs/source
revision=5c11a20accb11497270a5247a7f1e66ad04c956c
hf download nvidia/Cosmos3-DROID --repo-type dataset --revision "$revision" --local-dir "$root" \
  $(python -c 'import json,sys; print(*[name for name in json.load(open(sys.argv[1]))["files"] if name.startswith("success/")])' "$lock")
hf download KarlP/droid keep_ranges_1_0_1.json --revision bcb840c3b496533e0adf548a54b51f2f00057837 --local-dir "$root"
flux-action index-droid --source-root "$root" --filter "$root/keep_ranges_1_0_1.json" --revision "$revision" --only-available --output-dir outputs/index
count=0
for episode in $(python -c 'import json
episodes = json.load(open("outputs/index/manifest.json"))["episodes"]
print(*sorted(row["episode_index"] for row in episodes if row["n_frames"] >= 366))'); do
  dest=$(printf 'outputs/episode-%06d' "$episode")
  if test ! -f "$dest/manifest.json"; then
    flux-action prepare-droid --source-root "$root" --lock "$lock" --episode-index "$episode" --output "$dest" || continue
  fi
  python -c 'import sys,json,numpy as np; from lag import anchors; path=sys.argv[1]; sys.exit(not anchors(np.load(path+"/episode.npz")["state"], json.load(open(path+"/metadata.json"))["valid_ranges"]))' "$dest" || continue
  count=$((count+1))
  if ((count == 16)); then break; fi
done
echo "Prepared $count/16 eligible episodes"
test "$count" -gt 0
