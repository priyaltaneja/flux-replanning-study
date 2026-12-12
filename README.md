# How late can a FLUX 3 Action camera be?

**Question.** How much camera lag does FLUX 3 Action absorb before its commands leave its own seed-noise band, and does anything it already computes reveal the mismatch?

**Why.** On a real robot the camera pipeline (exposure, encode, transport) lags the joint encoders, and a stream can stall outright. FLUX conditions on one frame per camera plus the current joint state, so it sees a stale image next to a fresh state and has no way to tell.

**Method.** Offline, on real DROID episodes from BFL's pinned sample: at each anchor time `t`, feed the image from `t − δ` with the state from `t`, and compare the 32-step command chunk to the aligned one.

| δ (frames at 15 Hz) | Lag | Condition |
|---|---|---|
| +1, +3, +6 | 67, 200, 400 ms | camera late, state fresh |
| +30 | 2 s | frozen stream |
| −3, −6 | −200, −400 ms | control: image ahead of state |
| 0, second seed | – | noise floor: same inputs, new sampling seed |

Up to 16 episodes × 10 anchors (5 high-motion, one of them at a gripper transition; 5 low-motion; ≥33 frames apart) × 14 predictions. Low-motion anchors are the negative control: a late image of a still scene should stay at the floor.

## Metrics

- **Deviation**: peak and RMS |fault − clean| over 32 steps and 7 joints (rad). The plot shows peak deviation divided by that anchor's seed floor.
- **Lag tolerance**: smallest positive δ whose median peak deviation on moving anchors exceeds the 95th percentile of their seed floor; null if none does.
- **Alpha**: projection of (fault − clean at `t`) onto (clean at `t − δ` − clean at `t`). 1 means the command follows the image; 0 means it follows the state.
- **Detectors**, as AUROC against the clean rows per δ, with a 95% interval from resampling whole episodes:
  - *jump*: first commanded step vs. current state (rad/s)
  - *snap*: change between the conditioning latent and the first predicted latent
  - *surprise*: predicted future latents vs. the frames the camera then delivers (a repeated frame when frozen); needs future observations

## Run on Vast

Image `vastai/pytorch:cuda-12.8.1-auto`, 80 GB-class GPU, 150 GB disk, with git, uv and an FFmpeg that decodes AV1. `HF_TOKEN` needs access to `black-forest-labs/flux-3-action-droid` and `flux-3-action-base`.

```bash
export HF_HOME=/workspace/hf
bash setup.sh                        # flux-action at aea7863, weights, episodes; prints how many are eligible
source flux-action/.venv/bin/activate
python run.py --variant sd --smoke                        # one anchor: same-seed repeatability, nonzero floor, static 67 ms ≤ 2× floor
python run.py --variant sd && python analyze.py outputs/sd  # outputs/sd/lag.png, outputs/sd/results.json
python run.py --variant sd --clips 1                      # predicted video: clean | 400 ms late | frozen
```

- Use the activated Python, not `uv run`: a fresh `uv sync` removes NATTEN.
- The pinned sample may hold fewer than 16 eligible episodes; `episodes` in `results.json` is the real count.
- On an A100 80 GB one prediction takes ~27 s with `base` (4 steps × 2 guidance passes of the 7B DiT, GEMM-bound) and ~3.4 s with `sd` (1 step), so the full 2,240-prediction grid is only affordable with `sd`, BFL's deployment package.
- `run.py` skips episodes that already have `outputs/<variant>/episode-*.parquet`. Move them aside before changing settings.

## Run locally

```bash
uv run pytest -q                     # alignment and metrics on synthetic actions; no GPU
uv run python analyze.py outputs/sd  # after copying outputs/sd/*.parquet from the GPU box
```

## What this does and does not show

It shows whether lag changes the commands, in which direction, and how the change grows with δ, on at most 16 in-distribution episodes. It is not a task-failure estimate, and the detector AUROCs are descriptive, not a validated alarm threshold. Alpha is a projection, not proof of causal reliance on the image.
