# How often should a robot replan?

[Read the interactive study](https://flux-replanning-study.priyaltaneja15.workers.dev/) · [Explore one recorded command](https://flux-replanning-study.priyaltaneja15.workers.dev/#snapshots) · [View the results](outputs/compare/results.json)

FLUX 3 Action predicts 32 commands per call and π0.5 predicts 15. How much GPU time does FLUX save if the robot uses only the first K commands before replanning? On an H200, its estimated advantage falls from **2.29× to 1.07×** when both models keep two commands.

## What the replay measured

I replayed 160 DROID training recordings from four labs. Neither model controlled the arm. The scores measure agreement with the operator, not task success or safety.

- **Accuracy:** Across 2,169 matched snapshots, mean error over the first eight commands was 0.037 rad for FLUX and 0.062 rad for π0.5. Each error is the root mean square difference across seven joint angles, excluding the gripper.
- **Replanning:** I compared older and fresh predictions against the same recorded command in 5,061 pairs per model. Keeping eight commands added an estimated 31% error for FLUX and 60% for π0.5 relative to fresh predictions. I measured gaps of 4, 8 and 12 steps and interpolated from zero to estimate the [cutoffs](https://flux-replanning-study.priyaltaneja15.workers.dev/#results).

Longer recordings contribute more pairs. At three commands, FLUX’s estimated extra error was 10.08%, just over the 10% cutoff. In 829 of 2,000 resamples of whole recordings, three commands still fit that cutoff. I’d test both intervals before choosing one.

## Estimated GPU time

At 15 Hz, K commands cover `K / 15` seconds of motion. Each ratio divides π0.5’s GPU time per second of motion by FLUX’s. **Above 1× favors FLUX.**

| Commands kept (FLUX / π0.5) | H200 | B200 | RTX 6000 Pro | RTX 5090 |
| --- | ---: | ---: | ---: | ---: |
| Full plans (32 / 15) | 2.29× | 2.11× | 1.35× | 0.87× |
| 10% cutoff (2 / 2) | 1.07× | 0.99× | 0.63× | 0.41× |
| 25% cutoff (6 / 3) | 2.14× | 1.98× | 1.26× | 0.82× |

The estimates use [Black Forest Labs’ median call times, Table 4](https://bfl.ai/models/flux-3-action), not my own benchmarks. They assume the K measured with BF16 FLUX (`variants/sd`) carries over to FP8. BFL may have timed a different π0.5 checkpoint than openpi’s `pi05_droid_jointpos_polaris`. FLUX saw three camera views and π0.5 saw two.

## Reproduce the analysis

From the repository root, use [uv](https://docs.astral.sh/uv/) and Python 3.11 or newer. The included Parquet files are sufficient for CPU replay. Leave Python assertions enabled for the frozen analysis.

```sh
uv run --locked pytest -q
uv run --locked python analyze.py outputs/horizon
uv run --locked python analyze.py outputs/horizon-pi05
uv run --locked python compare.py
```

[Metrics and bootstrap](horizon.py) · [FLUX results](outputs/horizon/results.json) · [π0.5 results](outputs/horizon-pi05/results.json) · [Comparison plot](outputs/compare/compare.png) · [Site build and data export](site/README.md)

The [FLUX analysis record](outputs/horizon/freeze.txt) and [comparison record](outputs/compare/freeze.txt) document the rules fixed before each collection, code hashes and later changes. The comparison resamples whole recordings 2,000 times using the same draws for both models. Its intervals exclude timing uncertainty.

<details>
<summary>Optional: collect new predictions on a GPU</summary>

Copy the four setup and collection scripts into a fresh directory. The published files predate resume checks. New runs resume only when the model, episode manifest and spacing or FLUX reference match.

Use Bash on Linux, an NVIDIA GPU with at least 48 GB for FLUX, Git, uv, FFmpeg with AV1 decoding and Hugging Face access to the FLUX base and DROID repositories. Set `HF_TOKEN` or `HF_TOKEN_PATH` and a writable `HF_HOME` (default `/workspace/hf`). Allow space for source files and decoded camera arrays. π0.5 requires the default 40 episodes per lab.

```bash
source setup.sh
python collect.py --smoke && python collect.py
source setup_pi05.sh
python collect_pi05.py --smoke && python collect_pi05.py
```

π0.5 reuses the completed FLUX run’s frames and seeds. See the [source revisions and checksums](outputs/horizon.lock.json) and [episode list](outputs/episodes.txt).

</details>
