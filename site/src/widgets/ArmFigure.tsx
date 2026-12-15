import { useEffect, useState } from 'react';
import { PlaybackButton, usePlaybackVisible } from './playback';

/* Figure A · What a command contains.
   A schematic side view of a 7-joint Franka Panda that moves one joint at a time, with the eight numbers of a command
   updating beside it. J2, J4, J6 bend the arm in this view; J1 swings it about the vertical axis (seen here as the arm
   foreshortening); J3, J5, J7 twist a link about its own axis (shown as dials). Then the gripper closes: 0 = open, 1 = closed.
   Sample angles start from the Franka "ready" pose. Not to scale. */

const HOME = [0, -0.785, 0, -2.356, 0, 1.571, 0.785];
export const jointSweep = 0.5;
const PERIOD = 2.8;       // s per item
const ITEMS = 8;          // 7 joints + gripper
const TWIST = new Set([0, 2, 4, 6]);
const DEG = 180 / Math.PI;
const HUE = (i: number) => (i === 7 ? 'rose' : TWIST.has(i) ? 'teal' : 'sky');
const col = (i: number) => `var(--c-${HUE(i)})`, wash = (i: number) => `var(--c-${HUE(i)}-wash)`;

type Pose = { q: number[]; g: number };

function poseAt(item: number, phase: number): Pose {
  const q = HOME.slice();
  let g = 0;
  const s = Math.sin(2 * Math.PI * phase);
  if (item < 7) q[item] = HOME[item] + jointSweep * s;
  else g = 0.5 - 0.5 * Math.cos(2 * Math.PI * phase);
  return { q, g };
}

/* planar side-view geometry (SVG units, y down) */
const BX = 82, BY = 256;
const L_BASE = 88, L_UP = 112, L_FORE = 118, L_HAND = 34, FINGER = 22;
const labelOffsets = [[22, 0], [-22, 0], [-23, -8], [-8, -19], [10, -19], [21, -8]];
const dir = (a: number) => [Math.sin(a), -Math.cos(a)] as const;   // angle from vertical, clockwise

function geometry({ q, g }: Pose) {
  const up = 0.35 + (q[1] - HOME[1]);
  const fore = up + 1.75 - (q[3] - HOME[3]);
  const hand = fore + 0.6 + (q[5] - HOME[5]);
  const yaw = Math.cos(q[0] - HOME[0]);                               // J1: swing about vertical → foreshortening
  const P = (x: number, y: number) => [BX + (x - BX) * yaw, y] as const;
  const j1: [number, number] = [BX, BY - 16];
  const j2: [number, number] = [BX, BY - L_BASE];
  const [ux, uy] = dir(up), [fx, fy] = dir(fore), [hx, hy] = dir(hand);
  const j4: [number, number] = [j2[0] + ux * L_UP, j2[1] + uy * L_UP];
  const j3: [number, number] = [j2[0] + ux * L_UP * 0.5, j2[1] + uy * L_UP * 0.5];
  const j6: [number, number] = [j4[0] + fx * L_FORE, j4[1] + fy * L_FORE];
  const j5: [number, number] = [j4[0] + fx * L_FORE * 0.5, j4[1] + fy * L_FORE * 0.5];
  const j7: [number, number] = [j6[0] + hx * L_HAND * 0.55, j6[1] + hy * L_HAND * 0.55];
  const tip: [number, number] = [j6[0] + hx * L_HAND, j6[1] + hy * L_HAND];
  const joints = [j1, j2, j3, j4, j5, j6, j7].map(([x, y]) => P(x, y));
  const T = P(tip[0], tip[1]);
  const spread = 3 + 11 * (1 - g);
  const px = -hy, py = hx;                                           // unit normal to the hand direction
  const fingers = [-1, 1].map(sd => {
    const bx = T[0] + px * spread * sd, by = T[1] + py * spread * sd;
    return [bx, by, bx + hx * FINGER, by + hy * FINGER] as const;
  });
  return { joints, T, fingers, px, py, spread };
}

export function ArmSnapshot({ state }: { state: number[] }) {
  const arm = geometry({ q: state, g: state[7] });
  const path = 'M' + [[BX, BY], ...arm.joints, arm.T].map(point => point.join(' ')).join('L');
  return <svg viewBox="35 25 252 245" aria-hidden="true" fill="none" strokeLinecap="round" strokeLinejoin="round">
    <path d="M48 260H275" stroke="var(--line-2)" strokeWidth="3" />
    <path d={path} stroke="currentColor" strokeWidth="19" opacity=".2" />
    <path d={path} stroke="currentColor" strokeWidth="7" />
    {arm.joints.map(([left, top], index) => <circle key={index} cx={left} cy={top} r={index === 1 ? 12 : 7}
      fill={index === 1 ? 'currentColor' : 'var(--raised)'} stroke="currentColor" strokeWidth="4" />)}
    {arm.fingers.map(([left, top, endX, endY], index) => <path key={index} d={`M${arm.T.join(' ')}L${left} ${top}L${endX} ${endY}`} stroke="currentColor" strokeWidth="6" />)}
  </svg>;
}

function useReducedMotion() {
  const [r, setR] = useState(() => typeof matchMedia !== 'undefined' && matchMedia('(prefers-reduced-motion: reduce)').matches);
  useEffect(() => {
    const m = matchMedia('(prefers-reduced-motion: reduce)');
    const f = () => setR(m.matches); m.addEventListener('change', f); return () => m.removeEventListener('change', f);
  }, []);
  return r;
}

export function ArmFigure() {
  const reduced = useReducedMotion();
  const [playing, setPlaying] = useState(!reduced);
  const [pinned, setPinned] = useState(false);
  const [position, setPosition] = useState(0);
  const visible = usePlaybackVisible();

  useEffect(() => { if (reduced) setPlaying(false); }, [reduced]);
  useEffect(() => {
    if (!playing || !visible) return;
    let raf = 0, last = performance.now();
    const tick = (now: number) => {
      const dt = Math.max(0, Math.min(0.1, (now - last) / 1000)); last = now;
      setPosition(current => {
        const next = current + dt / PERIOD;
        return pinned ? Math.floor(current) + next % 1 : next % ITEMS;
      });
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [playing, pinned, visible]);

  const active = Math.floor(position);
  const pose = poseAt(active, position % 1);
  const G = geometry(pose);
  const values = [...pose.q, pose.g];
  const isGripper = active === 7;

  function selectItem(index: number) {
    if (index !== active) setPosition(index);
    setPinned(index !== active || !pinned);
  }

  function moveTo(value: number) {
    const angle = isGripper
      ? Math.acos(1 - 2 * value)
      : Math.PI - Math.asin(Math.max(-1, Math.min(1, (value - HOME[active]) / jointSweep)));
    setPosition(active + angle / (2 * Math.PI));
  }

  const linkPath = 'M' + [[BX, BY - 4], ...G.joints, G.T].map(([x, y]) => `${x.toFixed(1)} ${y.toFixed(1)}`).join(' L');
  const name = (i: number) => (i < 7 ? `J${i + 1}` : 'Gripper');

  return (
    <div style={{ display: 'flex', flexWrap: 'wrap', gap: '20px 36px', alignItems: 'center', justifyContent: 'center' }}>
      <pre className="command-example">
        <code><span>command</span> = [{values.map((value, index) => (
          <span key={index}><b style={index === active ? { background: wash(index), color: col(index) } : undefined}>{value.toFixed(2)}</b>{index === 7 ? ']' : ', '}</span>
        ))}</code>
      </pre>
      <div className="arm-view">
        <p>{isGripper ? 'The gripper closes and opens' : active === 0 ? 'J1 swings the whole arm about the vertical axis'
          : TWIST.has(active) ? `J${active + 1} twists the link about its own axis` : `J${active + 1} bends the arm`}</p>
        <svg viewBox="0 0 320 276" role="img"
          aria-label={`Schematic side view of a seven-joint robot arm. ${name(active)} is ${playing ? 'moving' : 'paused'}.`}>
          <line x1={8} x2={312} y1={BY + 8} y2={BY + 8} stroke="var(--line-2)" strokeWidth={1} />
          <path d={`M${BX - 26} ${BY + 8} L${BX - 20} ${BY - 4} L${BX + 20} ${BY - 4} L${BX + 26} ${BY + 8}`} fill="none" stroke="var(--ink-3)" strokeWidth={1.25} strokeLinejoin="round" />
          <path d={linkPath} fill="none" stroke="var(--ink-2)" strokeWidth={6} strokeLinecap="round" strokeLinejoin="round" opacity={0.18} />
          <path d={linkPath} fill="none" stroke="var(--ink-2)" strokeWidth={2.25} strokeLinecap="round" strokeLinejoin="round" />
          {G.fingers.map(([x1, y1, x2, y2], i) => (
            <line key={i} x1={x1} y1={y1} x2={x2} y2={y2} stroke={active === 7 ? col(7) : 'var(--ink-2)'} strokeWidth={active === 7 ? 3 : 2.25} strokeLinecap="round" />
          ))}
          <line x1={G.T[0] + G.px * G.spread} y1={G.T[1] + G.py * G.spread} x2={G.T[0] - G.px * G.spread} y2={G.T[1] - G.py * G.spread}
            stroke="var(--ink-2)" strokeWidth={2.25} strokeLinecap="round" />
          {G.joints.map(([x, y], i) => {
            const on = i === active, twist = TWIST.has(i);
            const [labelX, labelY] = i === 6 ? [G.px * 28, G.py * 28] : labelOffsets[i];
            const a = (values[i] - HOME[i]) * 1.6 - Math.PI / 2;          // dial needle (exaggerated ×1.6 so small twists read)
            return (
              <g key={i}>
                <circle cx={x} cy={y} r={on ? 8 : 5.5} fill={on ? wash(i) : 'var(--bg)'} stroke={on ? col(i) : 'var(--ink)'} strokeWidth={on ? 2 : 1.5} />
                {twist && <line x1={x} y1={y} x2={x + Math.cos(a) * (on ? 7 : 4.5)} y2={y + Math.sin(a) * (on ? 7 : 4.5)} stroke={on ? col(i) : 'var(--ink)'} strokeWidth={1.5} strokeLinecap="round" />}
                <text x={x + labelX} y={y + labelY} textAnchor="middle" dominantBaseline="central"
                  fontWeight={on ? 650 : 500} fill={on ? col(i) : 'var(--ink-2)'}>J{i + 1}</text>
              </g>
            );
          })}
        </svg>
      </div>

      <div style={{ flex: '1 1 250px', maxWidth: 480, paddingInline: 8, display: 'grid', gap: 2 }}>
        <PlaybackButton playing={playing} onClick={() => setPlaying(!playing)} />
        {values.map((val, i) => {
          const on = i === active, grip = i === 7;
          const frac = grip ? val : 0.5 + (val / Math.PI) * 0.5;          // track: −π…π for joints, 0…1 for gripper
          return (
            <button key={i} type="button" onClick={() => selectItem(i)} aria-pressed={pinned && on}
              style={{ display: 'grid', gridTemplateColumns: '62px 1fr 92px', alignItems: 'center', gap: 10, padding: '5px 8px', margin: '0 -8px',
                borderStyle: 'none', borderRadius: 7, background: on ? wash(i) : 'transparent', cursor: 'pointer', textAlign: 'left',
                borderTop: grip ? '1px solid var(--line)' : 'none', marginTop: grip ? 6 : 0, paddingTop: grip ? 9 : 5 }}>
              <span style={{ fontSize: 13.5, fontWeight: on ? 650 : 500, color: on ? 'var(--ink)' : 'var(--ink-2)' }}>{name(i)}</span>
              <span style={{ position: 'relative', height: 14 }} aria-hidden="true">
                <span style={{ position: 'absolute', left: 0, right: 0, top: 6.5, height: 1, background: 'var(--line-2)' }} />
                {!grip && <span style={{ position: 'absolute', left: '50%', top: 3, width: 1, height: 8, background: 'var(--line-2)' }} />}
                <span style={{ position: 'absolute', left: `calc(${(frac * 100).toFixed(2)}% - 4px)`, top: 3, width: 8, height: 8, borderRadius: 8,
                  background: on ? col(i) : 'var(--ink-2)' }} />
              </span>
              <span className="tnum" style={{ fontSize: 13.5, color: on ? 'var(--ink)' : 'var(--ink-2)', textAlign: 'right', whiteSpace: 'nowrap' }}>
                {grip ? <>{val.toFixed(2)} <span style={{ color: 'var(--ink-3)' }}>{val < 0.05 ? 'open' : val > 0.95 ? 'closed' : ''}</span></>
                  : <>{val.toFixed(2)} <span style={{ color: 'var(--ink-3)' }}>rad</span></>}
              </span>
            </button>
          );
        })}
        <div style={{ fontSize: 13, color: 'var(--ink-3)', marginTop: 8, lineHeight: 1.45 }}>
          {active < 7
            ? <>{name(active)} is at {(values[active] * DEG).toFixed(0)}°. Each sweep here spans ±{jointSweep} rad (±{(jointSweep * DEG).toFixed(0)}°).</>
            : <>The gripper value runs from 0 (open) to 1 (closed). It is recorded but not scored.</>}
        </div>
        {!playing && (
          <input type="range" min={isGripper ? 0 : HOME[active] - jointSweep} max={isGripper ? 1 : HOME[active] + jointSweep}
            step={0.005} value={values[active]} aria-label={`Move ${name(active)}`}
            aria-valuetext={isGripper ? `${Math.round(pose.g * 100)}% closed` : `${values[active].toFixed(2)} radians`}
            onChange={event => moveTo(event.target.valueAsNumber)} style={{ width: '100%', marginTop: 6, accentColor: 'var(--ink)' }} />
        )}
      </div>

    </div>
  );
}
