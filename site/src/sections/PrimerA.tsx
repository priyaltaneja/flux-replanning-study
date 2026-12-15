import { v, d } from '../data';
import { Section, Plain, Prose, Figure } from '../ui';
import { ArmFigure, jointSweep } from '../widgets/ArmFigure';
import { PlanLength } from '../widgets/PlanLength';
import { ControlLoop, Demonstration } from '../widgets/ControlLoop';

export function PrimerIntro() {
  return (
    <div className="prose">
      <p>
        I’ve never built anything in robotics, so I started with one instruction: “Put the marker in the cup.”
        I wanted to understand how those words turn into movement and what happens if I move the cup halfway through.
      </p>
      <a href="#part1">skip to the efficiency claim →</a>
    </div>
  );
}

export function P1() {
  const averageError = d.exec.flux[1];
  return (
    <Section id="p1" title="What a command tells the arm">
      <Plain>“Pick up the marker” sounds like one command to me. For the arm, even the first movement takes eight numbers: an angle for each of its seven joints and one more number for how far to close the gripper.</Plain>
      <Figure title="One command, 8 numbers" caption="DROID’s Franka Panda, shown from the side with sample angles. The dials show twists. Select a row to repeat that motion, select it again to cycle through the joints, or pause to move one by hand.">
        <ArmFigure />
      </Figure>
      <Prose>
        <p>
          <b>For scale:</b> each joint in the diagram moves {jointSweep} rad from the center to one side. Over the first {v.openpi_k} commands,
          FLUX’s average error was <b>{averageError.toFixed(3)} rad</b>. That’s about {(averageError * 180 / Math.PI).toFixed(1)}°, or roughly 1/{Math.round(jointSweep / averageError)} of that movement.
          One radian is about 57.3°, so 0.01 rad is about 0.57°.
        </p>
        <p>
          To score a command, I compared the angle the model predicted for each joint with the angle the person asked for.
          An overshoot on one joint shouldn’t cancel out an undershoot on another, so I squared the seven differences, averaged them
          and took the square root. That gave me one <b>error in radians</b> per command. I left out the gripper because
          its value measures how far it’s closed, not an angle.
        </p>
      </Prose>
    </Section>
  );
}

export function P2() {
  return (
    <Section id="p2" title="The control loop: look, plan, move"
      lede="The cameras show where the marker is, and the joint sensors tell the robot where its arm is. Together, those images and readings give the model an observation.">
      <Figure title="Picking up the marker and placing it in the cup">
        <ControlLoop />
      </Figure>
      <Prose>
        <p>
          The model learns to turn my instruction and that observation into a sequence of targets. That learned
          behavior is the <b>policy</b>. The <b>controller</b> moves the joints toward each target in turn. The next
          time the policy runs, it gets to see where the arm actually ended up and can adjust the plan. That’s what closes the loop.
        </p>
        <p>
          The distinction I kept coming back to was how often the arm moves versus how often the model looks again.
          At <b>{v.hz} Hz</b>, the arm executes {v.hz} commands a second. If the model predicted all {v.hz} at once,
          the arm could spend that entire second reaching for a cup I’ve already moved.
        </p>
      </Prose>
    </Section>
  );
}

export function P3() {
  return (
    <Section id="p3" title="Where the skill comes from: imitation"
      lede="In DROID, people used handheld controllers to guide real robot arms through everyday tasks. At any point in a recording, I can see what the cameras saw, where the arm was and what the person told it to do next.">
      <Figure title="The commands left to predict at each frame">
        <Demonstration />
      </Figure>
      <Prose>
        <p>
          Imagine pausing just as the gripper closes around the marker. The next few frames show the person lifting it
          high enough to clear the rim of the cup. In <b>imitation learning</b>, the model tries to predict those next
          commands from what it saw at the pause. Training adjusts its weights to bring its predictions closer to
          the person’s across many demonstrations.
        </p>
        <p>
          I used the DROID recordings for <b>replay</b>. Instead of training the models, I kept their weights fixed
          and scored their predictions against the person’s commands. If the person carries the marker around one side
          of the cup and the model predicts a path around the other, both paths could work. I’d still give the model
          a worse score because I’m measuring how closely it follows the person’s movements.
        </p>
      </Prose>
    </Section>
  );
}

export function P4() {
  return (
    <Section id="p4" title="Action chunks: plan many steps, use some">
      <Plain>FLUX gives me {v.flux_steps} commands in one go. That whole sequence is an <b>action chunk</b>. I can use all {v.flux_steps} commands or ask for a new plan after the first {v.openpi_k}. The number I use before asking again is <b>K</b>.</Plain>
      <Figure title="Commands used and discarded after one call"
        caption={<>Each cell represents 1/{v.hz} of a second. The highlighted commands are the ones the arm uses. I’ve fixed π0.5 at K = {v.openpi_k} for comparison, not because it’s the default.</>}>
        <div style={{ marginTop: 14 }}><PlanLength /></div>
      </Figure>
      <Prose>
        <p>
          At K = {v.openpi_k}, the arm follows the original plan for just over half a second. Even if the cameras
          pick up the cup moving, the policy doesn’t get to revise those {v.openpi_k} commands. That’s <b>open-loop execution</b>.
          The robot then discards the remaining {d.fsteps - d.openpi_k} commands and asks for a new plan using the latest observation.
        </p>
        <p>
          At a fixed command rate, the replanning rate is inversely proportional to K. If I cut K from {v.openpi_k} to {d.openpi_k / 2},
          I give the model twice as many chances to adjust for every second of motion.
        </p>
      </Prose>
    </Section>
  );
}
