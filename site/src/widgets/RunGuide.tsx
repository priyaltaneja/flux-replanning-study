import type { ReactNode } from 'react';
import { d, v, HZ, fmt } from '../data';
import replay from '../data/replay.json';
import { More } from '../ui';
import { PlanningTime } from './PlanningTime';
import { Src } from './plotkit';

export const LINKS = {
  first: 'https://docs.bfl.ai/flux_3/flux3_action_inference#first-prediction',
  loop: 'https://docs.bfl.ai/flux_3/flux3_action_inference#the-loop',
  table: 'https://docs.bfl.ai/flux_3/flux3_action_inference#plan-length-execution-interval-and-compute-time',
  perf: 'https://docs.bfl.ai/flux_3/flux3_action_inference#memory-and-performance',
  rtc: 'https://github.com/black-forest-labs/flux-action/blob/main/docs/setup.md#real-time-chunking',
  precision: 'https://github.com/black-forest-labs/flux-action/blob/main/docs/setup.md#precision',
  card: 'https://huggingface.co/black-forest-labs/flux-3-action-droid#out-of-scope-use',
  report: 'https://bfl.ai/models/flux-3-action',
  openpi: 'https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/examples/droid/main.py#L40-L42',
};

const longer = d.ks.f_s25.v;
const shorter = d.ks.f_s10.v;
function Step({ n, title, end, children, srcs }: { n: number; title: ReactNode; end?: boolean; children: ReactNode; srcs: ReactNode }) {
  return (
    <li className={end ? 'end' : undefined}>
      <span className="p3-node" aria-hidden="true">{n}</span>
      <h4>{title}</h4>
      {children}
      <div className="p3-srcs">{srcs}</div>
    </li>
  );
}

function Branch({ k, sub, children }: { k: ReactNode; sub?: ReactNode; children: ReactNode }) {
  return (
    <li>
      <div className="k">{k}{sub && <small>{sub}</small>}</div>
      <div className="say">{children}</div>
    </li>
  );
}

export function RunGuide() {
  const earlier = replay.frames[1].frame;
  const target = replay.frames.at(-1)!.frame;
  const interval = target - earlier;

  return (
    <ol className="p3-guide">
      <Step n={1} title="Check that FLUX’s commands match what the arm expects"
        srcs={<Src href={LINKS.first}>BFL docs · First prediction</Src>}>
        <p>
          I’d start with the same setup I used for replay. On a Linux machine with an NVIDIA GPU, I’d load the DROID
          policy and give it one recorded observation: the wrist camera image, two external views, the arm’s joint angles
          and the gripper state, along with the instruction.
        </p>
        <p>
          When I called <code>predict_action_chunk</code>, the output shape was <code>(1, {d.fsteps}, 8)</code>. That’s one observation,
          {' '}{d.fsteps} commands and eight numbers per command. The first seven are target angles in radians, one per joint.
          The last tells me how far to close the gripper. I’d check that the controller expects those angles in the same
          joint order, rather than speeds, and test the gripper separately. My replay score only covered the seven angles.
        </p>
      </Step>

      <Step n={2} title="Use the replay results to choose which replanning intervals to test"
        srcs={<><Src href={LINKS.table}>BFL docs · Plan length and execution interval</Src><Src href={LINKS.loop}>BFL docs · The loop</Src><Src href={LINKS.openpi}>openpi · DROID example</Src><Src>this study</Src></>}>
        <p>
          <b>FLUX predicts {d.fsteps} commands. My application decides how many to use.</b> In the{' '}
          <a href="#snapshots">frame {earlier} example</a>, setting K to {interval} would mean using the commands for frames
          {' '}{earlier} through {target - 1}. At frame {target}, I’d replace the old plan’s ninth command with the first one from a new plan.
          In replay, that new view came from the recording. In simulation, it would show where the arm actually ended up.
        </p>
        <p>
          I’d keep the command rate at {HZ} Hz and vary K. Each percentage below is the estimated increase in joint
          error compared with a fresh prediction at every step. Both predictions were scored against the same recorded command.
        </p>
        <ul className="p3-branches">
          <Branch k={`K = ${d.fsteps}`} sub={`${fmt.s(d.fsteps)} · reference`}>
            I’d start with BFL’s DROID setting. Using the whole plan takes the fewest calls, but I estimated <b>{v.f_ex32} extra error</b> in replay.
          </Branch>
          <Branch k={`K = ${d.openpi_k}`} sub={`${fmt.s(d.openpi_k)} · test`}>
            I borrowed this interval from an openpi DROID example. FLUX still had <b>{v.f_ex8} extra error</b>, above both of my cutoffs.
          </Branch>
          <Branch k={`K = ${longer}`} sub={`${fmt.s(longer)} · test`}>
            At <b>{fmt.pct(d.c2.flux[longer - 1])} extra error</b>, this was the longest interval within my {v.tol_loose} cutoff.
          </Branch>
          <Branch k={`K = ${shorter}`} sub={`${fmt.s(shorter)} · test`}>
            I estimated <b>{fmt.pct(d.c2.flux[shorter - 1])} extra error</b>. Keeping one more command brought that to {(d.c2.flux[shorter] * 100).toFixed(2)}%, just over my {v.tol_strict} cutoff.
          </Branch>
        </ul>
        <p>
          I took snapshots every {v.offset} frames and estimated what happened in between. That makes these{' '}
          <a href="#results">replay estimates</a> starting points for a test, not limits on how long the arm can move safely.
        </p>
        <More summary="How I’d set K in the control loop">
          <p>
            With <code>predict_action_chunk</code>, I’d send only <code>chunk[:, :K]</code> to the simulator, discard the rest,
            then capture the updated camera views and arm state together for the next call.
          </p>
          <p>
            With <code>select_action</code>, the policy queues the commands for me. I’d set <code>n_action_steps</code> to K
            before creating the policy and call <code>policy.reset()</code> between trials, after an intervention or when the task changes.
            Otherwise, the next command could still belong to the previous plan.
          </p>
        </More>
      </Step>

      <Step n={3} title="Test whether switching to FP8 changes task performance"
        srcs={<><Src href={LINKS.precision}>BFL setup guide · Precision</Src><Src href={LINKS.rtc}>BFL setup guide · Real-time chunking</Src></>}>
        <p>
          My GPU estimates assume I can keep the same number of commands when I switch from BF16 to FP8.
          I’d test that assumption by running both versions on the same GPU with the same tasks and starting positions.
        </p>
        <ul className="p3-branches">
          <Branch k={<code>variants/sd</code>} sub="BF16, one step">
            This is the version I used for replay. I’d use it first in simulation so I’m only changing K.
          </Branch>
          <Branch k={<code>variants/sd-fp8r</code>} sub="FP8r, one step">
            BFL reports timings in FP8. I’d load the separate FP8r package for the released DROID configuration and
            compare call times and task success at each K. A faster call saves less time if I have to replan more often.
          </Branch>
        </ul>
        <p>
          If I want FLUX to <a href="#p7">plan while the arm moves</a>, I need a model trained for real-time chunking
          and a separate loop that requests the next plan in the background. BF16 alone doesn’t enable that, and BFL’s
          FP8r packages don’t support it.
        </p>
      </Step>

      <Step n={4} title="Check whether the GPU can keep up"
        srcs={<><Src href={LINKS.report}>BFL report · Table 4</Src><Src href={LINKS.perf}>BFL docs · Memory and performance</Src><Src>this study · modeled cycle</Src></>}>
        <p>
          Both arms have to move for {fmt.s(longer)}. The first asks FLUX for one plan and follows all {longer} commands
          shown here. The second stops after every {shorter} commands to get a fresh view and plan again.
        </p>
        <PlanningTime commands={longer} interval={shorter} />
        <p>
          I used BFL’s median time per call and assumed the arm waits for each plan. On my own hardware, I’d time the
          whole process from camera capture to the first command. If the arm pauses too long, I’d check how much of that
          delay comes from the GPU before paying for a faster one.
        </p>
      </Step>

      <Step n={5} end title="Compare cost per successful task"
        srcs={<><Src href={LINKS.card}>BFL model card · Out-of-scope use</Src><Src>this study · proposed protocol</Src></>}>
        <p>
          I’d repeat the same tasks in simulation for each setting, first under steady conditions and then with a repeatable
          change halfway through the task. I’d track how often the robot finished without help, how long it took and how
          often someone had to step in.
        </p>
        <p>
          For each setup, I’d add up GPU and operator costs across all attempts, including retries and resets, then divide by
          the number of successful tasks. If K = {shorter} prevents enough retries, it could cost less per success than
          K = {longer} even though it uses more GPU time. I’d choose the lowest-cost setup that still meets the task’s
          reliability and timing requirements.
        </p>
        <p>
          Before any physical trials, I’d enforce speed, force and workspace limits and keep a hardware stop within reach.
          A good replay score doesn’t establish that the arm is safe around people.
        </p>
      </Step>
    </ol>
  );
}
