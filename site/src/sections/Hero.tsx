import { v } from '../data';
import { LINKS } from '../widgets/RunGuide';
import { Reach } from './Reach';
import './hero.css';

export function Hero() {
  return (
    <header className="intro">
      <h1>How often should a robot <a href="#idea" title="See what happens when the cup moves">replan?</a></h1>
      <div className="prose">
        <p>
          <a href={LINKS.report}>Black Forest Labs (BFL)</a> reports that FLUX 3 Action is <b><span>{v.claim_lo}–{v.claim_hi}×</span> as efficient</b> as π0.5 on workstation and data center GPUs.
          That calculation counts every command the models predict.
        </p>
        <p>
          I wanted to know how much of that advantage holds up if the robot asks for a new plan sooner.
          I replayed DROID recordings of people controlling a robot arm and compared each model’s predictions with the commands they sent.
        </p>
        <p>
          Neither model controlled the arm, so I couldn’t measure task success. I could narrow down <a href="#advice">which settings I’d try first</a>.
        </p>
      </div>
      <Reach />
    </header>
  );
}
