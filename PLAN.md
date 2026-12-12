# Final plan: camera-lag tolerance of FLUX 3 Action (offline, real DROID episodes)

Question: How much camera lag does FLUX absorb before its commands leave its own seed-noise band, and does anything it already computes reveal it?

Grid: condition on image from time tau and joint state from tau+delta.
- F1 cameras late, state fresh: delta = +1, +3, +6 frames (67/200/400 ms)
- F2 frozen stream: delta = +30 (2 s)
- Control (image ahead of state): delta = -3, -6
- Built-in negative control: low-motion anchors must sit at the noise floor

Data: 16 episodes from BFL's pinned Cosmos3-DROID files (prepare-droid --episode-index N), 10 anchors/episode (5 high-motion incl. gripper transition, 5 low-motion), >=33 frames apart. Seed 0 everywhere; seed 1 on clean only (noise floor). Base BF16, benchmarked settings. ~2,240 predictions, ~1-2 GPU-h.

Primary metric: lag tolerance (ms) = smallest delta where median paired deviation (max |a_fault - a_clean| over joints and 32 commands, rad) exceeds 95th pct of cross-seed floor on moving anchors.
Secondary: image-trust alpha = projection of (a_fault - a_clean(t)) onto (a_clean(tau) - a_clean(t)).
Detectors (AUROC per delta, episode-clustered bootstrap): jump = ||a0 - s||_inf * 15 Hz (rad/s); snap = ||z1_hat - z0||^2; through-fault surprise (expected ~blind to constant lag).
Money plot: x = delta (ms) incl. negative control; y = deviation / seed floor (log), line at 1; moving vs static; AUROC under each delta.
Allowed claims: existence, direction, dose-response on 16 in-distribution episodes. No task-failure claims, no validated operating point.

Code (~350 lines): tap.patch (2), run.py (120), score.py (110), plot.py (70), test_align.py (45).
Schedule: Sat G0 reproduce infer + determinism + decoded video sane; Sun G1 two episodes end-to-end, tests green, static control at floor; Mon G2 16 episodes, plot frozen; Tue memo, clips, rehearse (no experiments after noon). Stretch: same grid on guidance-distilled variant.
Call artifacts: money plot; one high-motion anchor with predicted video (clean / 400 ms / frozen) over joint traces; one-page memo.
Questions for BFL: (1) DROID's own camera-to-state latency — measured/augmented? is zero lag in-distribution? (2) does FLUX-mimic's partial denoising leave a usable predicted video for monitoring?
Cut: Isaac Sim/RoboLab, natural-failure detection + conformal operating points, wrist-only lag, camera swap, exposure, cross-seed video uncertainty, partial-denoising ablation, persistence-normalized score, HTML report, STAC/logpZO baselines.
