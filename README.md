# How late can a FLUX 3 Action camera be?

Compare commands with fresh state but delayed images to the same policy's clean, cross-seed variability. If commands change, can the action jump or the predicted video reveal the mismatch without another model? This is an offline sensitivity study, not a task-failure estimate or a validated alarm threshold.

## Vast.ai

Use `vastai/pytorch:cuda-12.8.1-auto`, an 80 GB-class GPU, 150 GB disk, Git, uv and FFmpeg with AV1 decoding. Provide `HF_TOKEN` through the environment with access to `black-forest-labs/flux-3-action-droid` and `black-forest-labs/flux-3-action-base`. From the repository root:

```bash
export HF_HOME=/workspace/hf
bash setup.sh
source flux-action/.venv/bin/activate
python run.py --smoke
python run.py --episodes 2
python analyze.py
python run.py
python analyze.py
python run.py --clips 1
```

Setup uses BFL commit `aea7863fbbbda1e282fa7bde2054e290bf09b3f8` and its pinned sample lock. Check the printed count: the files may not contain 16 episodes with ten feasible anchors. Failed conversions and insufficient spans are skipped. Never assume a full cohort; check `episodes` in the summary. Use the activated Python directly on Vast, not a fresh `uv sync` that removes NATTEN.

The smoke run checks exact same-seed repeatability, nonzero cross-seed deviation, and a heuristic 67 ms static deviation ≤ twice the floor. Investigate a failure before scaling up. Normal runs skip complete per-episode `outputs/episode-*.parquet` files; move them aside before changing settings. Clips show predicted clean, 400 ms late and 2 s frozen streams left to right.

## Local analysis

Run `uv run pytest -q` (Python ≥3.11). Copy only the episode parquets into `outputs/`, then `uv run python analyze.py`. All matching files enter `outputs/lag.png` and `outputs/results.json`. The test fixture uses synthetic actions; it does not validate CUDA inference.

## Reading the results

- At 15 Hz, image time is `t − delta` and state time is `t`. Negative offsets test images ahead. Each episode contributes five moving and five static anchors ≥33 frames apart in valid spans. Reserve one moving slot nearest a 0.5 gripper crossing, then rank by 12-frame joint displacement, preserving room for ten anchors. Static means relatively low motion, not identical pixels.
- Each anchor uses 14 calls: six faults, seven aligned seed-0 references and one fresh seed-1 reference. The first caption paraphrase stays fixed. Peak and RMS deviations use all 32 steps and seven joints (rad). The plot divides peak deviation by each anchor's seed floor before taking medians. Zero floors and undefined projections are omitted from those medians.
- Tolerance is the first positive offset whose **moving median peak** exceeds the moving floor's 95th percentile, or null if none does. The 2 s point simulates a freeze. Alpha projects the change onto the clean image-time command difference; 1 means full projection, not proven causal reliance.
- AUROC pools both strata against paired clean seed-0 rows at `t`. Intervals resample whole episodes 2,000 times (omitted for one episode). Jump measures first-step speed in rad/s. Snap measures first predicted latent change; surprise compares the full predicted future to a VAE-encoded delayed window or repeated frozen frame. Surprise needs future observations. Detector selection on this sample is descriptive only.
