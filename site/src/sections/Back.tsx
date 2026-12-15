import { v } from '../data';
import { Prose } from '../ui';
import { LINKS } from '../widgets/RunGuide';

export function Limits() {
  return (
    <Prose>
      <p>
        If the model aims just left of the cup and the person drops the marker inside, the next frame still shows
        the marker in the cup. I never see the consequences of the model’s own prediction. I can’t tell whether it
        would have missed, corrected course or made the next move harder.
      </p>
      <p>
        A different path can also work. Scoring an older and a fresh prediction against the same command helps me
        compare the two plans, but it can’t tell me which path would succeed or how long it’s safe to wait before replanning.
      </p>
      <p>
        Both models trained on DROID and may have seen these recordings. FLUX saw three camera views in my replay
        and π0.5 saw two. About a tenth of the training samples for the π0.5 PolaRiS fine-tune came from simulation.
        Those differences mean I can’t attribute the gap in error to model architecture alone.
      </p>
      <p>
        I don’t know whether BFL timed the same π0.5 checkpoint I tested. For FLUX, I assumed that switching from
        BF16 to FP8 wouldn’t change how many commands I could keep. The intervals on my GPU estimates reflect
        variation across recordings only. They don’t cover those assumptions or uncertainty in BFL’s timings.
      </p>
    </Prose>
  );
}

/* ============================================================================
   Footer
   ========================================================================== */
export function Footer({ repository }: { repository: string }) {
  return (
    <footer className="site-foot">
      <p>
        <b>Data:</b> {v.n_ep} DROID recordings from {v.lab_names}. <b>Claim and timings:</b> Black Forest Labs,{' '}
        <a href={LINKS.report}>FLUX 3 Action</a>. <b>Models:</b> FLUX 3 Action DROID one-step BF16 (<code>variants/sd</code>); π0.5{' '}
        <code>{v.pi_model}</code> from openpi.
      </p>
      <p>Independent study. Not affiliated with, produced by or endorsed by Black Forest Labs.{' '}
        <a href={repository}>View source on GitHub</a>
      </p>
    </footer>
  );
}
