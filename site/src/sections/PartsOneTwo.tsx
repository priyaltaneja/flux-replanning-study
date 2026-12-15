import { v, d, HZ } from '../data';
import { Section, Plain, Prose, Figure, More } from '../ui';
import { SameTarget, ReplayLimit } from '../widgets/SameTarget';
import replay from '../data/replay.json';
import { PairedBars } from '../widgets/PairedBars';

/* ---------- 01 · What a call returns (on-ramp for readers who skipped the primer) ---------- */
export function Model() {
  return (
    <Section id="model" title="What a call returns">
      {/* SRC: FLUX DROID plan = 32 steps, π0.5 = 15 steps, both at 15 Hz */}
      <Plain>The part of BFL’s comparison that caught my attention was how much motion each model plans in a single call.</Plain>
      <Prose>
        <p>
          FLUX returns {v.flux_steps} commands and π0.5 returns {v.pi_steps}. At {v.hz} commands a second, that gives me
          about {v.flux_s} seconds of motion from FLUX and one second from π0.5. Each box in the <a href="#p4">action chunk diagram</a> is
          one of those commands. I use <b>K</b> to count how many the arm follows before asking for another plan.
        </p>
      </Prose>
    </Section>
  );
}

/* ---------- 02 · Why a longer plan can cost less ---------- */
export function Claim() {
  const { flux, pi } = d.lat.H200;                       // ms per call, BFL
  const fs = d.fsteps / HZ, ps = d.psteps / HZ;          // seconds of motion per full plan, unrounded
  const fm = flux / fs, pm = pi / ps;                    // GPU ms per second of motion
  const milliseconds = (value: number) => `${value.toFixed(2)} ms`;
  return (
    <Section id="claim" title="Why a longer plan can cost less">
      <Plain>On an H200, BFL measured a median of {v.lat_f} ms per call for FLUX and {v.lat_p} ms for π0.5. The calls take almost the same time, yet FLUX plans more than twice as much motion.</Plain>
      <Prose>
        {/* SRC: BFL H200 median call times, FLUX 43.81 ms (FP8) and π0.5 46.96 ms (BF16), Table 4 */}
        <p>
          To compare the two on equal terms, I worked out the <a href="#p7">GPU time per second of motion</a>.
          The last pair of bars comes from dividing the time for one call by the seconds of motion in the full plan.
        </p>
      </Prose>
      <Figure title="GPU time and planned motion per call" caption="BFL’s H200 timings use FLUX in FP8 and π0.5 in BF16. Compare bars within each pair. The calculation assumes the arm uses every command.">
        <PairedBars groups={[
          { title: 'Inference per call', flux, pi, maximum: 50, format: milliseconds },
          { title: 'Motion per full plan', flux: fs, pi: ps, maximum: 2.5, format: value => `${value.toFixed(3)} s` },
          { title: 'Inference per second of motion', flux: fm, pi: pm, maximum: 50, format: milliseconds },
        ]} />
      </Figure>
      <Prose>
        <p>For each second of motion, I get {pm.toFixed(2)} ms of GPU time for π0.5 and {fm.toFixed(2)} ms for FLUX. Dividing the first by the second gives me an <b>efficiency ratio of {v.s1_h200}</b>. In other words, π0.5 needs a little over twice as much GPU time to plan the same duration of motion. That doesn’t mean the arm finishes the task twice as fast with FLUX.</p>
        {/* SRC: BFL's published range 1.34–2.28× across GPUs, using a rounded 2.13 s FLUX plan duration */}
        <p>
          The small difference from BFL’s published range comes down to rounding. BFL rounds the FLUX plan to {v.flux_s} seconds
          first. I kept the full value of {v.flux_steps} ÷ {v.hz} until the end. Across the RTX 6000 Pro, B200 and H200,
          that gives me {v.exact_lo}–{v.exact_hi}× instead of {v.claim_lo}–{v.claim_hi}×.
        </p>
      </Prose>
    </Section>
  );
}

/* ---------- 03 · Plans returned and commands used ---------- */
export function Assumption() {
  return (
    <Section id="assumption" title="How much of the plan the arm uses">
      <Plain>If I ask both models for a new plan after {v.openpi_k} commands, each call gives me the same {(d.openpi_k / HZ).toFixed(2)} seconds of motion. The extra {d.fsteps - d.openpi_k} commands FLUX predicted no longer save me any calls.</Plain>
      <Prose>
        {/* SRC: BFL reports 147,802 executed steps from 4,741 FLUX calls (31.2 per call) */}
        {/* SRC: openpi examples/droid/main.py sets open_loop_horizon = 8 */}
        <p>
          In one of BFL’s own tests, the robot used nearly the entire plan. BFL reports that it
          executed {v.bfl_steps} commands across {v.bfl_calls} FLUX calls. That’s an average of {v.bfl_exec} out of {v.flux_steps} commands per call.
        </p>
        <p>
          For π0.5, NVIDIA’s RoboLab client defaults to {v.pi_steps} commands. The generic openpi DROID example replans
          after {v.openpi_k}, though it expects ten velocity commands rather than the {v.pi_steps} position commands I tested.
          Instead of picking a default, I wanted to see how much the predictions changed as I waited longer to replan.
        </p>
      </Prose>
    </Section>
  );
}

/* ============================================================================
   Part 2 · The replay
   ========================================================================== */
export function Test() {
  const { frame: earlier, flux: oldPlan } = replay.frames[1];
  const { frame: target, flux: newPlan } = replay.frames.at(-1)!;
  const gap = target - earlier;
  const offset = Number(v.offset);
  return (
    <>
      <Prose>
        <p>
          I picked one moment in a recording and asked the same model to predict the person’s command twice.
          I changed how far in advance the model had to plan while keeping the command I scored it against exactly the same.
        </p>
        <p>
          In my replay, the person always controlled the arm. BFL let the models control it in RoboLab, a simulation
          of 120 tabletop tasks. That’s how BFL could report task success rates of {v.rl_sd}% for step-distilled FLUX
          in FP8 (Table 5) and {v.rl_pi}% for π0.5 (Table 1), while I could only measure agreement with the person.
        </p>
      </Prose>
      <Section id="snapshots" title="One command, predicted twice">
        <Prose>
          <p>
            I started at <b>frame {earlier}</b> with a snapshot of the camera images and joint readings, plus the task instruction.
            The first command in the plan was for frame {earlier} itself. To get the prediction for <b>frame {target}</b>, {gap} steps
            ahead, I saved the ninth command.
          </p>
          <p>
            Then, I advanced the recording to frame {target} and gave the same model a fresh snapshot. This time I
            took the first command in the plan. I kept the person’s actual command out of both calls and used it
            only to score the two predictions.
          </p>
        </Prose>
        <Figure title={<>Two predictions for frame {target}</>}
          caption={<>The arms show recorded poses. Change the model, joint or earlier frame to compare predictions against the same recorded command at frame {target}.</>}>
          <SameTarget />
        </Figure>
        <Prose>
          <p>
            On joint 2, the person asked for {replay.recordedCommand[1].toFixed(3)} rad. FLUX predicted {oldPlan.command[1].toFixed(3)} rad
            from frame {earlier} and {newPlan.command[1].toFixed(3)} rad from frame {target}. The second prediction lands much closer to the person’s command.
          </p>
          <p>
            Across <a href="#p1">all seven joints</a>, the error fell from {oldPlan.error.toFixed(3)} to {newPlan.error.toFixed(3)} rad.
            Subtracting the fresh error from the older one gave me <b>{(oldPlan.error - newPlan.error).toFixed(3)} rad</b> of
            extra error for sticking with the earlier plan.
          </p>
          <p>
            The older plan sometimes came closer, so I repeated the comparison across {v.n_ep} recordings to see what happened on average.
            Each snapshot could pair with several earlier ones, giving me {v.n_pairs} pairs from {v.n_plans} snapshots per model.
          </p>
        </Prose>
        <Figure title="Average extra error across the recordings, in radians" caption="All bars use the same scale. A longer bar means looking again brought the prediction closer to the person’s command, on average.">
          <PairedBars groups={d.delta.ages.map((age, index) => ({
            title: age + ' steps apart · ' + (age / HZ).toFixed(2) + ' s', flux: d.delta.flux[index], pi: d.delta.pi[index],
            maximum: 0.07, format: value => '+' + value.toFixed(3),
          }))} />
        </Figure>
        <Prose><p>
          With {gap} steps between snapshots, the average difference was {v.f_d8} rad for FLUX and {v.p_d8} rad for π0.5.
          That’s the extra error on the ninth command alone. If I replan after {v.openpi_k} commands, I never use that ninth one.
        </p></Prose>
      </Section>
      <Section id="replanning-limit" title="Choosing how many commands to keep">
        <Prose>
          <p>
            If I keep {v.openpi_k} commands, the first is fresh and the last is {d.openpi_k - 1} steps old. For each age,
            I calculated the extra error as a percentage of the fresh plan’s error. I call the average of those
            percentages over the commands I keep <b>staleness</b>.
          </p>
          <p>
            I set my main cutoff at {v.tol_strict} extra error. For FLUX, I estimated {(d.c2.flux[1] * 100).toFixed(2)}% across
            the first two commands. Including the third raised the average to {(d.c2.flux[2] * 100).toFixed(2)}%, just over my cutoff.
            The last count before crossing that line is my <b>replanning limit</b>, K*. In this example, I’d test replanning after two commands.
          </p>
        </Prose>
        <Figure title="FLUX’s average extra error by number of commands kept">
          <ReplayLimit />
        </Figure>
        <More summary="How I chose the recordings and calculated the averages">
          <Prose>
            <p>I took the first {v.per_lab} eligible successful recordings from each of {v.n_labs} DROID labs. They came from the training set, so this wasn’t a random sample or a test on held-out data.</p>
            <p>I started a replay window every {v.grid_frames} frames ({v.grid_s} s) wherever the recording qualified. In each window I took a snapshot every {offset} frames, from frame 0 through frame 32. Both models got the same arm states and seed numbers, though the same seed can produce different noise across models. FLUX saw three camera views and π0.5 saw two.</p>
            <p>For each gap, I added up the differences between older and fresh errors, then divided by the total fresh error for those same pairs. I averaged the resulting percentages for ages 0 through K − 1. At age 0 the plan is fresh, so the extra error is zero.</p>
            <p>For the {v.pi_steps} steps both models share, I measured gaps of 4, 8 and 12 steps. I drew straight lines between those measurements, starting at zero, and used the 12-step value for steps 13 and 14.</p>
            <p>For the full {d.fsteps}-command FLUX plan and its GPU estimates, I used {v.n_pairs_flux_native} pairs. I measured gaps every four steps through step 28 and kept that last value through step 31.</p>
          </Prose>
        </More>
      </Section>
    </>
  );
}
