import { useState, type ReactNode } from 'react';
import { usePlayback } from './playback';
import { v, d, HZ, fmt } from '../data';
import { Slider } from '../ui';
import { MarginRow, RowName, Cells, INK } from './rows';
import './PlanLength.css';

const N = d.fsteps;
const P = d.psteps;
const PI_K = d.openpi_k;
const H = 24;
const pct = (count: number) => `${(count / N) * 100}%`;

const timeline = Array.from({ length: N }, (_, index) => {
  const limit = index + 1;
  const last = Math.max(limit, PI_K) + 1;
  return Array.from({ length: last + 1 }, (_, step) => ({ limit, step, last }));
}).flat();
const chunks = Array.from({ length: N + 1 }, (): number[] => []);
timeline.forEach(({ limit }, index) => chunks[limit].push(index));
const tour = [PI_K, 16, N, 2, 4].flatMap(limit => chunks[limit]);

function duration(index: number) {
  const { step, last } = timeline[index];
  if (step === 0) return 950;
  if (step === last) return 1500;
  return 330;
}

function Chunk({ who, limit, step, progress }: { who: 'flux' | 'pi'; limit: number; step: number; progress: ReactNode }) {
  const flux = who === 'flux';
  const count = flux ? N : P;
  const done = step > limit;
  const used = Math.min(limit, Math.max(0, step - 1));
  return (
    <MarginRow label={<RowName who={who} name={flux ? 'FLUX 3 Action' : 'π0.5'}
      sub={<>{count} steps · {flux ? v.flux_s : v.pi_s} s{!flux && ` · K = ${PI_K}`}</>} />}>
      <div className="chunk-header tnum">
        <b>{done ? `${limit} used · replan` : step ? `Command ${step} of ${limit}` : `Robot will use ${limit}`}</b>
        <span>{count - limit} of {count} discarded</span>
      </div>
      <div className="chunk-strip" style={{ height: H }} aria-hidden="true">
        <Cells n={count} cols={N} used={limit} who={who} height={H} />
        {step === 0 && <div className="chunk-preview" style={{ width: pct(limit), color: INK[who] }}>{progress}</div>}
        <div className="chunk-used" style={{ width: pct(used), background: INK[who] }} />
        {step > 0 && !done && <div className="chunk-current" style={{ left: pct(used), width: pct(1) }} />}
        <div className="chunk-boundary" style={{ left: pct(limit) }} />
      </div>
      <div className="chunk-call tnum" style={{ left: `clamp(4em, ${pct(limit)}, 100% - 4em)` }}>next call · {fmt.s(limit)}</div>
    </MarginRow>
  );
}

export function PlanLength() {
  const [manualK, setManualK] = useState<number | null>(null);
  const { value, select, control, highlight } = usePlayback(manualK === null ? tour : chunks[manualK], duration);
  const { limit, step } = timeline[value];
  const callsPerS = HZ / limit;

  function setK(next: number) {
    setManualK(next);
    select(chunks[next][0]);
  }

  return (
    <div className="plan-length">
      <Chunk who="flux" limit={limit} step={step} progress={highlight} />
      <Chunk who="pi" limit={PI_K} step={step} progress={highlight} />
      <MarginRow>
        <Slider label="Commands FLUX uses before the next call (K)" value={limit} min={1} max={N} onChange={setK} ticks={[1, 8, 16, 24, 32]} />
        <div className="chunk-controls">
          {control}
          <span>Slow motion</span>
          <label><input type="checkbox" checked={manualK === null} onChange={event => setManualK(event.target.checked ? null : limit)} /> Cycle K values</label>
        </div>
        <p className="say tnum">FLUX uses <b>{limit} of {N}</b> commands for {fmt.s(limit)} of motion · {callsPerS.toFixed(1)} {callsPerS === 1 ? 'call' : 'calls'} per second.</p>
      </MarginRow>
    </div>
  );
}
