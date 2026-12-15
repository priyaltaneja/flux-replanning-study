import { useState } from 'react';
import { d, v, HZ } from '../data';
import { useWidth, line, band, Tip, DASH, INK, type Pt } from './plotkit';

const A = d.c1;
const YMAX = 0.12;
const LAST = d.fsteps - 1;          // 31
const PLAST = d.psteps - 1;         // 14
const r3 = (x: number) => x.toFixed(3);

export function AccuracyChart() {
  const [ref, W] = useWidth<HTMLDivElement>();
  const [hx, setHx] = useState<number | null>(null);
  const narrow = W < 560;
  const H = narrow ? 270 : 320;
  const m = { l: 38, r: narrow ? 44 : 56, t: 14, b: 38 };
  const pw = W - m.l - m.r, ph = H - m.t - m.b;
  const X = (k: number) => m.l + (k / LAST) * pw;
  const Y = (e: number) => m.t + ph - (e / YMAX) * ph;
  const pts = (vals: number[]) => vals.map((e, i) => [X(i), Y(e)] as Pt);
  const xticks = narrow ? [0, 8, 16, 24, 31] : [0, 4, 8, 12, 16, 20, 24, 28, 31];
  const yticks = [0, 0.03, 0.06, 0.09, 0.12];

  // bracket over steps 0–7 (first-eight averages), drawn beneath both curves
  const bY = Y(0.019);
  const onMove = (clientX: number, el: Element) => {
    const r = el.getBoundingClientRect();
    const k = Math.round(((clientX - r.left - m.l) / pw) * LAST);
    setHx(Math.max(0, Math.min(LAST, k)));
  };
  const label = `Line chart of error against the recorded command at each step of the plan. FLUX is lower than π0.5 at every one of the ${v.pi_steps} steps they share: ${v.f_e0} versus ${v.p_e0} radians at step 0, ${v.f_e14} versus ${v.p_e14} at step 14. FLUX continues alone to step 31, ending at ${v.f_e31}. Averaged over the first eight steps: FLUX ${v.f_x8}, π0.5 ${v.p_x8} radians.`;

  return (
    <div ref={ref} className="p3-chart">
      <svg width={W} height={H} role="img" aria-label={label} tabIndex={0}
        onKeyDown={e => {
          if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') { e.preventDefault(); setHx(k => Math.max(0, Math.min(LAST, (k ?? -1) + (e.key === 'ArrowRight' ? 1 : -1)))); }
          if (e.key === 'Escape') setHx(null);
        }}
        onBlur={() => setHx(null)}>
        {yticks.map(t => (
          <g key={t}>
            <line className="c-grid" x1={m.l} x2={m.l + pw} y1={Y(t)} y2={Y(t)} />
            <text className="c-tick" x={m.l - 8} y={Y(t) + 4} textAnchor="end">{t === 0 ? '0' : t.toFixed(2)}</text>
          </g>
        ))}
        <line className="c-axis" x1={m.l} x2={m.l + pw} y1={Y(0)} y2={Y(0)} />
        {xticks.map(k => <text key={k} className="c-tick" x={X(k)} y={m.t + ph + 18} textAnchor="middle">{k}</text>)}
        <text className="c-tick" x={m.l + pw} y={H - 2} textAnchor="end">step in the plan · {HZ} steps = 1 s</text>

        {/* where π0.5's plan ends */}
        <line x1={X(PLAST)} x2={X(PLAST)} y1={m.t + 4} y2={Y(0)} stroke="var(--line-2)" strokeDasharray="2 3" />
        <text className="c-tick" x={(X(PLAST) + X(LAST)) / 2} y={Y(A.flux[LAST]) - 26} textAnchor="middle">FLUX only</text>

        <path className="c-band" style={{ fill: INK.pi }} d={band(pts(A.piHi), pts(A.piLo))} />
        <path className="c-band" style={{ fill: INK.flux }} d={band(pts(A.fluxHi), pts(A.fluxLo))} />
        <path className="c-line" style={{ stroke: INK.pi }} strokeDasharray={DASH.pi} d={line(pts(A.pi))} />
        <path className="c-line" style={{ stroke: INK.flux }} d={line(pts(A.flux))} />

        <text className="c-end" x={X(PLAST) + 8} y={Y(A.pi[PLAST]) + 4} style={{ fill: INK.pi }}>π0.5</text>
        <text className="c-end" x={X(LAST) + 8} y={Y(A.flux[LAST]) + 4} style={{ fill: INK.flux }}>FLUX</text>

        {/* the one annotation */}
        <path d={`M${X(0)} ${bY - 5} V${bY} H${X(7)} V${bY - 5}`} fill="none" stroke="var(--ink-2)" strokeWidth={1} />
        <text className="p3-anno" x={X(0)} y={bY + 16}>
          {narrow ? 'Steps 0–7, mean: ' : 'Mean over steps 0–7: '}
          <tspan style={{ fill: INK.flux }} fontWeight={600}>FLUX {v.f_x8}</tspan>
          <tspan dx={4}>·</tspan>
          <tspan dx={4} style={{ fill: INK.pi }} fontWeight={600}>π0.5 {v.p_x8}</tspan>
          {narrow ? '' : ' rad'}
        </text>

        {hx != null && (
          <g pointerEvents="none">
            <line className="c-cross" x1={X(hx)} x2={X(hx)} y1={m.t} y2={Y(0)} />
            <circle r={4} cx={X(hx)} cy={Y(A.flux[hx])} style={{ fill: INK.flux, stroke: 'var(--bg)', strokeWidth: 2 }} />
            {hx <= PLAST && <circle r={4} cx={X(hx)} cy={Y(A.pi[hx])} style={{ fill: INK.pi, stroke: 'var(--bg)', strokeWidth: 2 }} />}
          </g>
        )}
        <rect x={m.l} y={m.t} width={pw} height={ph} fill="transparent" style={{ touchAction: 'pan-y' }}
          onPointerMove={e => onMove(e.clientX, e.currentTarget.ownerSVGElement!)} onPointerLeave={() => setHx(null)} />
      </svg>
      {hx != null && (
        <Tip x={X(hx)} y={Y(hx <= PLAST ? A.pi[hx] : A.flux[hx]) - 4} width={W}>
          <b>Step {hx}</b> <span className="dim">· {(hx / HZ).toFixed(2)} s ahead</span><br />
          FLUX {r3(A.flux[hx])} rad <span className="dim">({r3(A.fluxLo[hx])}–{r3(A.fluxHi[hx])})</span><br />
          {hx <= PLAST
            ? <>π0.5 {r3(A.pi[hx])} rad <span className="dim">({r3(A.piLo[hx])}–{r3(A.piHi[hx])})</span></>
            : <span className="dim">π0.5’s plan has ended</span>}
        </Tip>
      )}
    </div>
  );
}
