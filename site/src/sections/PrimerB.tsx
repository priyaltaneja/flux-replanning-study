import { v, d, fmt, HZ } from '../data';
import { Section, Plain, Prose, Figure } from '../ui';
import { ModelPaths, MovingCup, SeedSpread, Timing } from '../widgets/PrimerFigures';

export function P5() {
  const fluxEighth = d.seed.flux[7];
  const piEighth = d.seed.pi[7];
  const degrees = (radians: number) => (radians * 180 / Math.PI).toFixed(2);
  return (
    <Section id="p5" title="From noise to a plan"
      lede="If I ask for a new plan and the arm changes course, it’s tempting to assume the model noticed something. I wanted to see how much the plan could change even when the scene stayed exactly the same.">
      <Prose>
        <p>
          Each time I ask for a plan, the model starts with random numbers laid out like the commands in an action chunk.
          It uses the scene and my instruction to turn those numbers into joint targets and gripper commands.
          Each update is a <b>sampling step</b>. A single step can change the entire plan before the arm moves at all.
        </p>
        <p>
          I picked {v.n_second} of the {v.n_plans} moments in my replay and gave each model the same images, joint readings
          and instruction twice. I changed only the <b>seed</b>, which determines the starting numbers.
        </p>
      </Prose>
      <Figure title="Average difference between two predictions, in radians"
        caption="Each dot compares the same command in two plans from one model. A lower line means the model repeated itself more closely. The chart ends at the last step both models predict.">
        <SeedSpread />
      </Figure>
      <Prose>
        <p>
          On the first command, the two predictions differed by {v.f_seed0} rad on average for FLUX and {v.p_seed0} rad for π0.5.
          What stood out to me was how much that gap grew without anything in the scene changing.
        </p>
        <p>
          By the 8th command, the average difference between two predictions was {fmt.rad(fluxEighth)} rad ({degrees(fluxEighth)}°)
          for FLUX and {fmt.rad(piEighth)} rad ({degrees(piEighth)}°) for π0.5, which is about {(piEighth / fluxEighth).toFixed(1)}× more variation in π0.5.
        </p>
        <p>
          If I moved the cup and π0.5 changed its prediction by 4°, I couldn’t tell from that change alone whether it
          noticed the cup. I was already seeing that much variation just by changing the seed.
        </p>
        <p>
          FLUX was more consistent with itself. To find out whether it was also <a href="#results">closer to the person’s commands</a>,
          I first had to make sure I was comparing the same kind of prediction.
        </p>
      </Prose>
    </Section>
  );
}

export function P6() {
  return (
    <Section id="p6" title="Two ways to turn a scene into actions"
      lede="I give both models the instruction “Put the marker in the cup,” along with camera images and readings from the arm. They use that information in different ways.">
      <Figure title="Inside one call"
        caption="Each dot is a sampling step. Each cell is a command. The dots don’t measure time because the models do different amounts of work in each step.">
        <ModelPaths />
      </Figure>
      <Prose>
        <p>
          <b className="c-flux">FLUX 3 Action</b> predicts the arm’s actions and future video together.
          As it plans how to lift the marker, it also predicts what the cameras might see as the arm moves.
          I tested the step-distilled version of FLUX, which compresses the original model’s {v.passes_f4} sampling
          steps into a single step that produces all {v.flux_steps} commands.
        </p>
        <p>
          <b className="c-pi">π0.5</b> processes the camera images and my instruction just once. A smaller part
          of the model then uses that same information to refine all {v.pi_steps} commands together over {v.passes_p} sampling steps.
        </p>
        <p>
          For my comparison, the important difference was <b>what each number in a command meant</b>. FLUX predicts
          where each joint should end up (position). Physical Intelligence’s standard π0.5 DROID model predicts how
          fast each joint should move (velocity). I used PolaRiS (<code>{v.pi_model}</code>), a version of π0.5 fine-tuned
          to predict positions. That let me score both models against the same recorded joint targets.
        </p>
      </Prose>
    </Section>
  );
}

export function P7() {
  const latency = d.lat.H200.flux;
  const factor = (count: number) => (latency / 1000 / (count / HZ)).toFixed(3);
  return (
    <Section id="p7" title="The cost of replanning"
      lede="If I want the robot to notice sooner that I’ve moved the cup, I can ask it to replan more often. Each call takes time, so the arm might have to stop and wait for an answer.">
      <Figure title="Waiting for a plan versus planning while moving" caption="This example uses 200 ms of motion at a time (three commands at 15 Hz). The wait measures the pause between movements, excluding startup. These are illustrative timings.">
        <Timing />
      </Figure>
      <Prose>
        <p>
          With <b>synchronous control</b>, the arm and the model take turns. The arm finishes one chunk, then waits
          while the model plans the next one. With <b>real-time chunking</b>, the model can start planning while the
          arm is still moving. BFL’s approach requires a model trained for that overlap, and the version of FLUX
          behind its efficiency claim doesn’t support it.
        </p>
        <p>
          Even if the arm never has to wait, the GPU still spends time generating each plan.
          I used BFL’s <b>real-time factor</b> to compare how much GPU time each model needs for one second of motion.
          At {v.hz} Hz, the first K commands cover <b>K ÷ {v.hz}</b> seconds of motion. I divide the time for one call
          by that duration. A lower factor means less GPU time for the same amount of motion.
        </p>
        <p>
          On an H200, BFL measured {v.lat_f} ms for one FLUX call. If I use all {d.fsteps} commands, that one call
          gives me {v.flux_s} seconds of motion. Asking for a new plan after just {d.openpi_k} commands doesn’t make
          the call any faster. It means I need {d.fsteps / d.openpi_k} calls to cover the same amount of motion,
          which brings the real-time factor up from {factor(d.fsteps)} to {factor(d.openpi_k)}.
        </p>
      </Prose>
    </Section>
  );
}

export function P8() {
  return (
    <Section id="idea" title="What if the cup moves?">
      <Plain>Just as the arm lifts the marker, I slide the cup across the table. By then, the model has already planned where to release the marker.</Plain>
      <Figure title="The original plan and the new plan after the cup moves">
        <MovingCup />
      </Figure>
      <Prose>
        <p>
          If I move the cup just a little, the marker might still land inside it. Once the rim moves past the spot
          where the arm plans to let go, the marker misses. A fresh view gives the model a chance to adjust the path.
          That can help even when the cup stays put, since the arm itself can drift from where the model expected it to be.
        </p>
        <p>
          I couldn’t move the cup in a recording, so I split the problem in two. I used <a href="#claim">BFL’s timings</a> to
          estimate how much GPU time I’d save by sticking with an older plan. Then, I used <a href="#test">replay</a> to measure
          how much further its predictions were from the person’s commands.
        </p>
      </Prose>
    </Section>
  );
}
