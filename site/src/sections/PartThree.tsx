import type { ReactNode } from 'react';
import { v, d, HZ, fmt } from '../data';
import { PairedBars } from '../widgets/PairedBars';
import { Plain, Prose, Figure, CI, More } from '../ui';
import { AccuracyChart } from '../widgets/AccuracyChart';
import { StalenessChart } from '../widgets/StalenessChart';
import { CostTable, commandCounts } from '../widgets/CostTable';
import { RunGuide } from '../widgets/RunGuide';

const r3 = (x: number) => x.toFixed(3);
const pc = (value: number) => Math.abs(value - .1) < .005 || Math.abs(value - .25) < .005 ? `${(value * 100).toFixed(2)}%` : fmt.pct(value);
const x2 = (x: number) => `${x.toFixed(2)}×`;
const secs = (k: number) => (k / HZ).toFixed(2);
const GPUS = d.eff.gpus as string[];
const SZ = d.sizing as Record<'s1' | 's2' | 's3a' | 's3b', { K_flux: number; K_pi: number; adv: Record<string, number>; ci: Record<string, number[] | null> }>;
const NA = ({ children }: { children: ReactNode }) => <span className="na">{children}</span>;

function RefTable({ head, rows, numeric }: { head: ReactNode[]; rows: ReactNode[][]; numeric: number[] }) {
  return (
    <div className="table-wrap">
      <table>
        <thead><tr>{head.map((h, i) => <th key={i} className={numeric.includes(i) ? 'n' : undefined}>{h}</th>)}</tr></thead>
        <tbody>{rows.map((r, ri) => <tr key={ri}>{r.map((c, i) => <td key={i} className={numeric.includes(i) ? 'n' : undefined}>{c}</td>)}</tr>)}</tbody>
      </table>
    </div>
  );
}

function AccuracyTables() {
  const a = d.c1, ex = d.exec;
  return (
    <More summary="Error by step, with intervals">
      <div className="p3-ref" style={{ display: 'grid', gap: 12 }}>
        <p className="note">Mean error of the command at each position in the plan, in radians, with 95% intervals.</p>
        <RefTable head={['Step', 'Seconds ahead', 'FLUX', 'π0.5']} numeric={[0, 1, 2, 3]}
          rows={a.flux.map((_, i) => [
            String(i), secs(i),
            <CI v={a.flux[i]} lo={a.fluxLo[i]} hi={a.fluxHi[i]} f={r3} />,
            i < d.psteps ? <CI v={a.pi[i]} lo={a.piLo[i]} hi={a.piHi[i]} f={r3} /> : <NA>plan ended</NA>,
          ])} />
        <h4>Mean error over the first K commands</h4>
        <p className="note">The first K commands run from step 0 through step K − 1. For example, the first {v.openpi_k} commands cover steps 0 through {d.openpi_k - 1}.</p>
        <RefTable head={['Commands', 'FLUX (rad)', 'π0.5 (rad)']} numeric={[1, 2]}
          rows={[
            ...ex.K.map((k, i) => [`First ${k}`, <CI v={ex.flux[i]} lo={ex.fluxLo[i]} hi={ex.fluxHi[i]} f={r3} />, <CI v={ex.pi[i]} lo={ex.piLo[i]} hi={ex.piHi[i]} f={r3} />]),
            [`Whole plan (${d.fsteps} vs ${d.psteps})`, <CI v={ex.full.v} lo={ex.full.lo} hi={ex.full.hi} f={r3} />,
              <CI v={ex.pi[ex.pi.length - 1]} lo={ex.piLo[ex.piLo.length - 1]} hi={ex.piHi[ex.piHi.length - 1]} f={r3} />],
          ]} />
      </div>
    </More>
  );
}

function StalenessTables() {
  const s = d.c2, o = d.c3, h2h = o.h2h, ks = d.ks;
  const cell = (val: (number | null)[], lo: (number | null)[], hi: (number | null)[], i: number) =>
    val[i] == null ? <NA>not available</NA> : i === 0 ? '0%' : <CI v={val[i]!} lo={lo[i]} hi={hi[i]} f={pc} />;
  const kci = (k: { v: number | null; lo: number | null; hi: number | null }) => <CI v={k.v} lo={k.lo} hi={k.hi} f={String} />;
  return (
    <More summary="Staleness by K and replanning limits, both references">
      <div className="p3-ref" style={{ display: 'grid', gap: 12 }}>
        <p className="note">Average extra error over the first K commands, as a share of the fresh plan&rsquo;s error, with 95% intervals.
          With step {v.offset} as the reference, π0.5&rsquo;s {d.psteps}-command plan supports comparisons only up to K = {h2h}; FLUX
          values beyond that come from its own longer run.</p>
        <RefTable head={['K', 'Seconds', 'FLUX, first command', 'π0.5, first command', `FLUX, step ${v.offset}`, `π0.5, step ${v.offset}`]}
          numeric={[0, 1, 2, 3, 4, 5]}
          rows={s.flux.map((_, i) => [
            String(i + 1), secs(i + 1),
            cell(s.flux, s.fluxLo, s.fluxHi, i), cell(s.pi, s.piLo, s.piHi, i),
            <>{cell(o.flux, o.fluxLo, o.fluxHi, i)}{i + 1 > h2h && <> <span className="ci">own run</span></>}</>,
            i < o.pi.length ? cell(o.pi, o.piLo, o.piHi, i) : <NA>not available</NA>,
          ])} />
        <h4>Replanning limit K*, with 95% intervals</h4>
        <RefTable head={['Reference', 'Tolerance', 'FLUX K*', 'π0.5 K*']} numeric={[2, 3]}
          rows={[
            ['First command', v.tol_strict, kci(ks.f_s10), kci(ks.p_s10)],
            ['First command', v.tol_loose, kci(ks.f_s25), kci(ks.p_s25)],
            [`Step ${v.offset}`, v.tol_strict, <>{kci(ks.f_o10)} <span className="ci">own run</span></>, kci(ks.p_o10)],
            [`Step ${v.offset}`, v.tol_loose, <NA>not reached by K = {v.off_native_k}, own run</NA>, kci(ks.p_o25)],
          ]} />
        <p className="note">I resampled whole recordings to estimate uncertainty in staleness and the replanning limit. Cost estimates use the
          first-command reference; the step-{v.offset} rows are a sensitivity check.</p>
      </div>
    </More>
  );
}

export function Results() {
  return (
    <>
      <Plain>When I kept the first {v.openpi_k} commands instead of asking for a fresh plan at every step, the average extra error was <b>{v.f_ex8} for FLUX</b> and <b>{v.p_ex8} for π0.5</b>. Each percentage is relative to that model’s own fresh predictions.</Plain>

      <h3>How closely the models matched the person</h3>
      <Prose>
        <p>
          Earlier, I found that FLUX was more <a href="#p5">consistent with itself</a>. It also came closer to the person’s
          commands, on average, at every step the models shared. Over the first {v.openpi_k} commands, marked by the bracket,
          FLUX averaged {v.f_x8} rad of error and π0.5 averaged {v.p_x8} rad.
        </p>
        <p>
          The chart starts at step 0, the command the arm would use right away. Moving right means looking further
          ahead in the same plan. The lower the line, the closer the predicted angles were to the person’s targets.
        </p>
      </Prose>
      <Figure title="Error against the recorded command, in radians"
        caption={<>Each line averages {v.n_plans} plans. The shading shows a 95% interval from resampling whole recordings {v.resamples} times,
          with the same draws for both models. Hover or use the arrow keys for individual steps.</>}>
        <AccuracyChart />
      </Figure>
      <Prose>
        <p>
          What matters for replanning is that <b>neither line starts at zero</b>. Even with a fresh view, the models
          make errors. I can’t attribute all the error later in a plan to how long I waited.
        </p>
      </Prose>
      <AccuracyTables />

      <h3>The extra error from keeping a plan</h3>
      <Prose>
        <p>
          This is where the <a href="#snapshots">two predictions for the same moment</a> come in. I used the fresh prediction’s
          error as a baseline. The new call gets both a newer observation and a different random draw, so the difference
          reflects both changes.
        </p>
        <p>
          The horizontal axis now counts commands kept, starting at K = 1. Each line shows the average extra error
          across those commands. The dots mark the last count within my tolerance, K*. Switching from {v.tol_strict} to {v.tol_loose} moves
          the dots without changing either model’s predictions.
        </p>
      </Prose>
      <Figure title="Staleness against a fresh plan’s first command"
        caption={<>Shading shows the 95% interval. I measured gaps of {v.offset}, 8 and 12 steps. Both estimates of K* = {v.k_f_s10} rely on interpolation between zero and the first measured gap.</>}>
        <StalenessChart />
      </Figure>
      <Prose>
        <p>
          At my main cutoff of {v.tol_strict}, the dots line up at <b>{v.k_f_s10} commands for both models</b>.
          FLUX nearly gets a third: the estimate at K = 3 is {(d.c2.flux[2] * 100).toFixed(2)}%. A small change in the
          cutoff would change the result, which is why I’d treat this as a starting point for a test on the arm.
        </p>
        <p>
          At {v.tol_loose}, I could keep {v.k_f_s25} commands from FLUX ({v.k_f_s25_s} s of motion) and {v.k_p_s25} from π0.5
          ({v.k_p_s25_s} s). That’s twice as much motion per FLUX call, even though I’d be discarding most of both plans.
        </p>
        <p>
          Keeping every command, as BFL’s calculation assumes, raised the average extra error to {v.f_ex32} over FLUX’s {v.flux_steps} commands
          and {v.p_ex15} over π0.5’s {v.pi_steps}. These percentages describe the increase in prediction error, not the chance of missing the cup.
        </p>
      </Prose>
      <h3>When both plans have to look ahead</h3>
      <Prose><p>So far, the fresh plan only had to predict what to do immediately. I repeated the comparison with the target {v.offset} steps further into the future. Both plans now had to anticipate what the person would do next.</p></Prose>
      <Figure title={`Average extra error over ${d.openpi_k} age gaps`}
        caption={`Both pairs average gaps 0 through ${d.openpi_k - 1}. Against fresh step ${v.offset}, that means comparing steps ${v.offset} through ${Number(v.offset) + d.openpi_k - 1}, not the first ${d.openpi_k} commands executed.`}>
        <PairedBars groups={[d.c2, d.c3].map((series, index) => ({
          title: `Against fresh step ${index ? v.offset : 0}`, maximum: 1, format: fmt.pct,
          flux: series.flux[d.openpi_k - 1], pi: series.pi[d.openpi_k - 1],
        }))} />
      </Figure>
      <Prose><p>That one change brought the average extra error down from {v.f_ex8} to {v.f_ex8o} for FLUX and from {v.p_ex8} to {v.p_ex8o} for π0.5. FLUX still had less extra error, though the size of the gap depended on the comparison. For GPU costs, I used the fresh plan’s first command because the arm could use it immediately.</p></Prose>
      <StalenessTables />
    </>
  );
}

function CostTables() {
  const bf16 = d.lat_bf16 as Record<string, number>;
  const ci = (s: { adv: Record<string, number>; ci: Record<string, number[] | null> }, g: string) =>
    <CI v={s.adv[g]} lo={s.ci[g]?.[0]} hi={s.ci[g]?.[1]} f={x2} />;
  return (
    <More summary="BFL’s call times and the ratio intervals">
      <div className="p3-ref" style={{ display: 'grid', gap: 12 }}>
        <p className="note">BFL Table 4: median end-to-end latency per predicted chunk, in milliseconds. Prompt text cached, camera
          encoding recomputed for every request. BFL publishes no FP8 timing for π0.5.</p>
        <RefTable head={['GPU', 'FLUX one-step FP8', 'FLUX one-step BF16', <>π<sub>0.5</sub> BF16</>]} numeric={[1, 2, 3]}
          rows={GPUS.map(g => [g, d.lat[g as keyof typeof d.lat].flux.toFixed(2), bf16[g].toFixed(2), d.lat[g as keyof typeof d.lat].pi.toFixed(2)])} />
        <h4>Efficiency ratio with 95% intervals</h4>
        <RefTable head={['GPU', <>Full plans ({commandCounts('s1')})</>, <>{v.tol_loose} ({commandCounts('s3b')})</>,
          <>{v.tol_strict} ({commandCounts('s3a')})</>, `Both at ${SZ.s2.K_flux}`]} numeric={[1, 2, 3, 4]}
          rows={GPUS.map(g => [g, x2(SZ.s1.adv[g]), ci(SZ.s3b, g), ci(SZ.s3a, g), x2(SZ.s2.adv[g])])} />
        <p className="note">FLUX timed in FP8, π0.5 in BF16, as BFL published them. Intervals reflect the replanning limit only.</p>
      </div>
    </More>
  );
}

export function Verdict() {
  const keep = (SZ.s3b.K_flux / SZ.s3b.K_pi) / (SZ.s1.K_flux / SZ.s1.K_pi);
  const b10 = SZ.s3a.ci.B200!;
  const h10 = SZ.s3a.ci.H200!;
  return (
    <>
      <Plain>On the H200, FLUX’s efficiency ratio fell from <b>{v.s1_h200}</b> with full plans to <b>{v.s3a_h200}</b> at my {v.tol_strict} cutoff. At {v.tol_loose}, it was still <b>{v.s3b_h200}</b>. The difference came down to how many commands I could keep from each call.</Plain>
      <Prose>
        <p>
          I kept BFL’s median time per call for each model and replaced the full plan lengths with the K values
          from my replay. As before, I divided π0.5’s GPU time per second of motion by FLUX’s. At 1×, they use
          the same amount of GPU time.
        </p>
        <p>
          BFL timed FLUX in FP8 and π0.5 in BF16, two ways of representing numbers
          inside a model. I ran the step-distilled FLUX DROID model (<code>sd</code>) in BF16. Applying my results to
          BFL’s timings assumes I could keep the same number of commands in FP8.
        </p>
      </Prose>
      <Figure title="Relative GPU efficiency by replanning interval">
        <div style={{ marginTop: 10 }}><CostTable /></div>
      </Figure>
      <Prose>
        <p>
          At {v.tol_strict}, I kept {SZ.s3a.K_flux} commands from each model. Both need the same number of calls for a
          second of motion, so only the time per call matters. Keeping {SZ.s2.K_flux} commands from each instead would
          cut the number of calls for both models by the same proportion, leaving the ratio unchanged.
        </p>
        <p>
          At {v.tol_loose}, FLUX gives me {SZ.s3b.K_flux} usable commands for every {SZ.s3b.K_pi} from π0.5. That’s close to
          the original proportion of {SZ.s1.K_flux} to {SZ.s1.K_pi}. Dividing those two proportions gives me {keep.toFixed(4)},
          so I retain {(keep * 100).toFixed(2)}% of the full-plan <em>ratio</em> on every GPU. That’s different from keeping {v.keep_b} of the time saved.
        </p>
        <p>
          At {v.tol_strict}, the entire H200 interval favored FLUX ({x2(h10[0])}–{x2(h10[1])}).
          On the B200, the ratio fell from {v.s1_b200} with full plans to {v.s3b_b200} at {v.tol_loose} and {v.s3a_b200} at {v.tol_strict}.
          The last interval, {x2(b10[0])}–{x2(b10[1])}, includes a tie.
        </p>
        <p>
          On the RTX 6000 Pro, changing the cutoff actually flipped which model used less GPU time. FLUX came out ahead
          with full plans ({v.s1_r6000}) and at {v.tol_loose} ({v.s3b_r6000}). At {v.tol_strict}, π0.5 came out ahead ({v.s3a_r6000}).
          On the RTX 5090, π0.5 used less GPU time in all four comparisons, including the case where I kept {SZ.s2.K_flux} commands from each plan.
        </p>
      </Prose>
      <CostTables />
      <Prose>
        <p>
          I found that FLUX’s efficiency advantage depends on how much of its plan I can use before requesting a new one.
          What I still don’t know is how much prediction error actually matters. If I allow {v.tol_loose} more error instead
          of {v.tol_strict}, does the robot become noticeably worse at completing the task, or am I asking it to replan more often than it needs to?
        </p>
      </Prose>
    </>
  );
}

export function Advice() {
  return (
    <>
      <Plain>If I were evaluating FLUX 3 Action for deployment, I’d want to understand how often I need to request a new plan, what hardware I need to support that frequency and how those decisions affect task performance and cost.</Plain>
      <Prose>
        <p>
          My experiments gave me a starting point for answering those questions. Here’s how I’d approach testing those tradeoffs before deploying the model.
        </p>
      </Prose>
      <div className="figure-body"><RunGuide /></div>
    </>
  );
}
