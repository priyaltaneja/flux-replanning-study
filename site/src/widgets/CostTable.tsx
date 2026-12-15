import { Fragment } from 'react';
import { d, v } from '../data';
import { useWidth } from './plotkit';

type Key = 's1' | 's3b' | 's3a';
const S = d.sizing as Record<Key | 's2', { K_flux: number; K_pi: number; adv: Record<string, number>; ci: Record<string, number[] | null> }>;
const GPUS = d.eff.gpus as string[];
const TIER = d.eff.tier as string[];
export const commandCounts = (key: Key) => <>FLUX: {S[key].K_flux} · π<sub>0.5</sub>: {S[key].K_pi}</>;
const COLS = [
  { key: 's1', title: 'Full plans' },
  { key: 's3b', title: `${v.tol_loose} tolerance` },
  { key: 's3a', title: `${v.tol_strict} tolerance` },
] as const;
const MAX = 2.5;
const EMPH = 'H200';
const x2 = (x: number) => `${x.toFixed(2)}×`;

function Strip({ val, ci, hot, w }: { val: number; ci: number[] | null; hot: boolean; w: number }) {
  const pad = 6, X = (r: number) => pad + (r / MAX) * (w - 2 * pad);
  const ink = hot ? 'var(--accent)' : 'var(--ink-2)';
  return (
    <svg width={w} height={18} aria-hidden="true" style={{ display: 'block', overflow: 'visible' }}>
      <line x1={X(0)} x2={X(MAX)} y1={9} y2={9} stroke="var(--line)" />
      <line x1={X(1)} x2={X(1)} y1={1} y2={17} stroke="var(--ink-3)" strokeWidth={1} />
      {ci && <line x1={X(ci[0])} x2={X(ci[1])} y1={9} y2={9} stroke={ink} strokeWidth={1.5} strokeLinecap="round" />}
      <circle cx={X(val)} cy={9} r={4.5} fill={ink} stroke="var(--bg)" strokeWidth={1.5} />
    </svg>
  );
}

function ScaleKey({ w }: { w: number }) {
  const pad = 6, X = (r: number) => pad + (r / MAX) * (w - 2 * pad);
  return (
    <svg width={w} height={30} aria-hidden="true" style={{ display: 'block', overflow: 'visible' }}>
      <line x1={X(1)} x2={X(1)} y1={18} y2={30} stroke="var(--ink-3)" />
      <text className="c-tick" x={X(1)} y={12} textAnchor="middle" style={{ fill: 'var(--ink-2)', fontWeight: 600 }}>1×</text>
      <text className="c-tick" x={X(2)} y={12} textAnchor="middle">2×</text>
    </svg>
  );
}

export function CostTable() {
  const [ref, W] = useWidth<HTMLDivElement>();
  const wide = W >= 640;
  const scenarios = COLS.map(({ key, title }) =>
    `${title}, commands kept (FLUX: ${S[key].K_flux}, π0.5: ${S[key].K_pi}): ${GPUS.map(gpu => `${gpu} ${x2(S[key].adv[gpu])}`).join(', ')}.`
  ).join(' ');
  const label = `Efficiency ratio by GPU. ${scenarios} Above 1×, FLUX uses less GPU time per second of motion; below 1×, π0.5 does.`;

  return <div ref={ref} className="p3-cost" role="img" aria-label={label}>{wide ? <Wide W={W} /> : <Narrow W={W} />}</div>;
}

function Wide({ W }: { W: number }) {
  {
    const nameW = 150, numW = 58, gap = 18;
    const stripW = Math.floor((W - nameW - 3 * (numW + gap)) / 3) - 4;
    const grid = `${nameW}px repeat(3, ${numW}px ${stripW}px)`;
    return (
      <>
        <div className="p3-cost-grid" style={{ gridTemplateColumns: grid, columnGap: 0 }}>
          <div className="p3-cost-head"><b>GPU</b><span>Commands kept →</span></div>
          {COLS.map(c => (
            <div key={c.key} className="p3-cost-head" style={{ gridColumn: 'span 2', paddingLeft: gap }}>
              <b>{c.title}</b><span>{commandCounts(c.key)}</span>
            </div>
          ))}
          <div />
          {COLS.map(c => <Fragment key={c.key}><div /><div><ScaleKey w={stripW} /></div></Fragment>)}
          {GPUS.map((g, gi) => (
            <Fragment key={g}>
              <div className="p3-cost-gpu"><b>{g}</b><span>{TIER[gi]}</span></div>
              {COLS.map(c => (
                <Fragment key={c.key}>
                  <div className="p3-cost-num" style={{ paddingLeft: gap, color: g === EMPH ? 'var(--accent)' : undefined }}>{x2(S[c.key].adv[g])}</div>
                  <div className="p3-cost-cell"><Strip val={S[c.key].adv[g]} ci={S[c.key].ci[g]} hot={g === EMPH} w={stripW} /></div>
                </Fragment>
              ))}
            </Fragment>
          ))}
        </div>
      </>
    );
  }
}

function Narrow({ W }: { W: number }) {
  // narrow: one block per scenario, GPUs as rows, so the shared scale stays wide enough to read
  const nameW = 116, numW = 50;
  const stripW = W - nameW - numW - 8;
  return (
    <>
      {COLS.map(c => (
        <div key={c.key} className="p3-cost-block">
          <div className="p3-cost-head"><b>{c.title}</b><span>Commands kept · {commandCounts(c.key)}</span></div>
          <div className="p3-cost-grid" style={{ gridTemplateColumns: `${nameW}px ${numW}px ${stripW}px` }}>
            <div /><div /><ScaleKey w={stripW} />
            {GPUS.map(g => (
              <Fragment key={g}>
                <div className="p3-cost-gpu"><b>{g}</b></div>
                <div className="p3-cost-num" style={{ color: g === EMPH ? 'var(--accent)' : undefined }}>{x2(S[c.key].adv[g])}</div>
                <div className="p3-cost-cell"><Strip val={S[c.key].adv[g]} ci={S[c.key].ci[g]} hot={g === EMPH} w={stripW} /></div>
              </Fragment>
            ))}
          </div>
        </div>
      ))}
    </>
  );
}
