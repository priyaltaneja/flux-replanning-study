import { useState } from 'react';
import { d, v, HZ } from '../data';
import { Segmented } from '../ui';
import { Cells } from './rows';
import { useWidth, line, band, Tip, DASH, INK, type Pt } from './plotkit';

const C = d.c2;
const KS = d.ks;
const YMAX = 1.2;
const KMAX = d.psteps;               // 15
type Tol = 25 | 10;
const KSTAR: Record<Tol, { f: typeof KS.f_s25; p: typeof KS.p_s25 }> = { 25: { f: KS.f_s25, p: KS.p_s25 }, 10: { f: KS.f_s10, p: KS.p_s10 } };
const pct0 = (x: number) => `${Math.round(x * 100)}%`;
const pct2 = (x: number) => `${(x * 100).toFixed(2)}%`;
const span = (k: { lo: number | null; hi: number | null }) => `${k.lo}–${k.hi}`;

export function StalenessChart() {
  const [tol, setTol] = useState<Tol>(10);
  const [ref, W] = useWidth<HTMLDivElement>();
  const [hk, setHk] = useState<number | null>(null);
  const narrow = W < 560;
  const H = narrow ? 320 : 380;
  const m = { l: 42, r: narrow ? 46 : 56, t: 14, b: 40 };
  const pw = W - m.l - m.r, ph = H - m.t - m.b;
  const X = (k: number) => m.l + ((k - 1) / (KMAX - 1)) * pw;
  const Y = (e: number) => m.t + ph - (e / YMAX) * ph;
  const pts = (vals: number[]) => vals.map((e, i) => [X(i + 1), Y(e)] as Pt);
  const t = tol / 100;
  const ks = KSTAR[tol];
  const kf = ks.f.v!, kp = ks.p.v!;
  const xticks = Array.from(new Set([...(narrow ? [1, 3, 6, 9, 12, 15] : [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]), kf, kp])).sort((a, b) => a - b);
  const yticks = [0, 0.25, 0.5, 0.75, 1];
  const fNext = C.flux[kf];            // FLUX at K* + 1 (just over the line)
  const nearMiss = fNext - t < 0.01;   // 10%: K = 3 is 10.08%, just over

  const label = `Staleness over 1 to ${KMAX} commands. At K = ${v.openpi_k}, π0.5 reaches ${v.p_ex8} versus ${v.f_ex8} for FLUX. At the ${tol}% tolerance FLUX stays within it through K = ${kf} and π0.5 through K = ${kp}.`;

  return (
    <div style={{ display: 'grid', gap: 14 }}>
      <div className="p3-ctl">
        <Segmented value={tol} onChange={setTol}
          options={[{ value: 10 as Tol, label: '10% tolerance' }, { value: 25 as Tol, label: '25% tolerance' }]} />
        <p className="p3-readout" aria-live="polite">
          <span style={{ color: INK.flux }}>FLUX</span> stays within {tol}% through <b>K = {kf}</b> <span className="muted">(95% interval {span(ks.f)})</span>,{' '}
          <span style={{ color: INK.pi }}>π0.5</span> through <b>K = {kp}</b> <span className="muted">({span(ks.p)})</span>.
        </p>
      </div>
      <div ref={ref} className="p3-chart">
        <svg width={W} height={H} role="img" aria-label={label} tabIndex={0}
          onKeyDown={e => {
            if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') { e.preventDefault(); setHk(k => Math.max(1, Math.min(KMAX, (k ?? 0) + (e.key === 'ArrowRight' ? 1 : -1)))); }
            if (e.key === 'Escape') setHk(null);
          }}
          onBlur={() => setHk(null)}>
          {yticks.map(y => (
            <g key={y}>
              <line className="c-grid" x1={m.l} x2={m.l + pw} y1={Y(y)} y2={Y(y)} />
              <text className="c-tick" x={m.l - 8} y={Y(y) + 4} textAnchor="end">{pct0(y)}</text>
            </g>
          ))}
          <line className="c-axis" x1={m.l} x2={m.l + pw} y1={Y(0)} y2={Y(0)} />
          {xticks.map(k => {
            const hot = k === kf || k === kp;
            return (
              <text key={k} className="c-tick" x={X(k)} y={m.t + ph + 18} textAnchor="middle"
                style={hot ? { fill: 'var(--ink)', fontWeight: 650 } : undefined}>{k}</text>
            );
          })}
          <text className="c-tick" x={m.l + pw} y={H - 2} textAnchor="end">{narrow ? 'K · commands used' : `K, commands used before replanning · ${HZ} = 1 s`}</text>

          <path className="c-band" style={{ fill: INK.pi }} d={band(pts(C.piHi), pts(C.piLo))} />
          <path className="c-band" style={{ fill: INK.flux }} d={band(pts(C.fluxHi), pts(C.fluxLo))} />

          {/* tolerance rule */}
          <line x1={m.l} x2={m.l + pw} y1={Y(t)} y2={Y(t)} stroke="var(--ink)" strokeWidth={1.25} style={{ transition: 'all .25s' }} />
          <text className="p3-anno" x={m.l + pw} y={Y(t) - 7} textAnchor="end" style={{ fontWeight: 600 }}>{tol}% tolerance</text>

          <path className="c-line" style={{ stroke: INK.pi }} strokeDasharray={DASH.pi} d={line(pts(C.pi))} />
          <path className="c-line" style={{ stroke: INK.flux }} d={line(pts(C.flux))} />
          <text className="c-end" x={X(KMAX) + 8} y={Y(C.pi[KMAX - 1]) + 4} style={{ fill: INK.pi }}>π0.5</text>
          <text className="c-end" x={X(KMAX) + 8} y={Y(C.flux[KMAX - 1]) + 4} style={{ fill: INK.flux }}>FLUX</text>

          {/* K* marks: drop line to the axis, dot on the curve */}
          {[{ k: kp, e: C.pi[kp - 1], who: 'pi' as const }, { k: kf, e: C.flux[kf - 1], who: 'flux' as const }].map(s => (
            <g key={s.who}>
              <line x1={X(s.k)} x2={X(s.k)} y1={Y(s.e) + 5} y2={Y(0)} stroke={INK[s.who]} strokeWidth={1} strokeDasharray="2 3" />
              <circle cx={X(s.k)} cy={Y(s.e)} r={4.5} style={{ fill: INK[s.who], stroke: 'var(--bg)', strokeWidth: 2 }} />
            </g>
          ))}
          {nearMiss && (
            <g>
              <circle cx={X(kf + 1)} cy={Y(fNext)} r={5} fill="none" stroke={INK.flux} strokeWidth={1.5} />
              <text className="p3-anno" x={X(kf + 1) + 10} y={Y(fNext) + 18}>FLUX at K = {kf + 1}: {pct2(fNext)}{!narrow && ', just over'}</text>
            </g>
          )}

          {hk != null && (
            <g pointerEvents="none">
              <line className="c-cross" x1={X(hk)} x2={X(hk)} y1={m.t} y2={Y(0)} />
              <circle r={4} cx={X(hk)} cy={Y(C.flux[hk - 1])} style={{ fill: INK.flux, stroke: 'var(--bg)', strokeWidth: 2 }} />
              <circle r={4} cx={X(hk)} cy={Y(C.pi[hk - 1])} style={{ fill: INK.pi, stroke: 'var(--bg)', strokeWidth: 2 }} />
            </g>
          )}
          <rect x={m.l} y={m.t} width={pw} height={ph} fill="transparent" style={{ touchAction: 'pan-y' }}
            onPointerMove={e => {
              const r = e.currentTarget.ownerSVGElement!.getBoundingClientRect();
              const k = Math.round(1 + ((e.clientX - r.left - m.l) / pw) * (KMAX - 1));
              setHk(Math.max(1, Math.min(KMAX, k)));
            }}
            onPointerLeave={() => setHk(null)} />
        </svg>
        {hk != null && (
          <Tip x={X(hk)} y={Y(C.pi[hk - 1]) - 4} width={W}>
            <b>K = {hk}</b> <span className="dim">· {(hk / HZ).toFixed(2)} s of motion</span><br />
            FLUX {pct2(C.flux[hk - 1])} <span className="dim">({pct0(C.fluxLo[hk - 1])}–{pct0(C.fluxHi[hk - 1])})</span><br />
            π0.5 {pct2(C.pi[hk - 1])} <span className="dim">({pct0(C.piLo[hk - 1])}–{pct0(C.piHi[hk - 1])})</span>
          </Tip>
        )}
      </div>
      <div className="limit-motion tnum">
        <b>Motion per call at {tol}% tolerance</b>
        {(['flux', 'pi'] as const).map(model => {
          const count = model === 'flux' ? kf : kp;
          return <div key={model}>
            <span>{model === 'flux' ? 'FLUX' : 'π0.5'}</span>
            <div aria-hidden="true"><Cells n={KMAX} cols={KMAX} used={count} who={model} height={20} /></div>
            <span>{count} steps · {(count / HZ).toFixed(2)} s</span>
          </div>;
        })}
        <p aria-live="polite">{kf === kp ? 'Both models replan equally often.' : `π0.5 needs ${kf / kp} calls for every FLUX call.`}{' '}
          At BFL’s H200 timings, that gives FLUX <b>{tol === 10 ? v.s3a_h200 : v.s3b_h200}</b> the motion per second of inference.
        </p>
      </div>
    </div>
  );
}
