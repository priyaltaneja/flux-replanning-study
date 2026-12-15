import { useEffect, useRef, useState } from 'react';
import { d, v, fmt } from '../data';
import { Slider } from '../ui';
import { DASH, INK, line, useWidth } from './plotkit';
import { Cells } from './rows';
import { usePlayback } from './playback';
import './primer.css';

const teal = 'var(--c-teal)', rose = 'var(--c-rose)', violet = 'var(--c-violet)';

export function SeedSpread() {
  const [ref, width] = useWidth<HTMLDivElement>();
  const last = d.psteps - 1;
  const { value: selected, select: setSelected, control, playing, motion, reduced } = usePlayback(
    Array.from({ length: last + 1 }, (_, index) => index), step => step === last || step === 0 ? 3000 : 1150);
  const stepX = (step: number) => 40 + (width - 132) * step / last;
  const valueY = (value: number) => 174 - value * 1600;
  return <div ref={ref} className="seed-chart">
    <svg width={width} height="210" role="img" aria-label={`Mean difference between two plans from different seeds, in radians. From step 0 to ${last}, FLUX goes from ${v.f_seed0} to ${v.f_seed14}, π0.5 from ${v.p_seed0} to ${v.p_seed14}.`}
      onPointerDown={event => {
        const offset = event.clientX - event.currentTarget.getBoundingClientRect().left - stepX(0);
        const step = Math.round(last * offset / (stepX(last) - stepX(0)));
        setSelected(Math.max(0, Math.min(last, step)));
      }}>
      {[0, .025, .05, .075, .1].map(value => <g key={value} transform={`translate(0 ${valueY(value)})`}>
        <path d={`M40 0H${stepX(last)}`} stroke="var(--line)" /><text x="32" y="4" textAnchor="end">{value}</text>
      </g>)}
      {[0, 4, 8, last].map(step => <text key={step} x={stepX(step)} y="196" textAnchor="middle">{step}</text>)}
      <text x={stepX(last) + 14} y="196">Plan step</text>
      <g className="seed-cursor" transform={`translate(${stepX(selected)} 0)`}>
        <path d="M0 14V174" stroke="var(--ink-3)" strokeDasharray="3 4" />
        {!reduced && <path key={selected} className="stage-trace" style={motion} pathLength="1" d="M0 14V174" stroke="var(--ink-2)" strokeWidth="2" />}
      </g>
      {(['flux', 'pi'] as const).map(model => {
        const values = d.seed[model].slice(0, last + 1);
        return <g key={model} style={{ fill: INK[model] }}>
          <path d={line(values.map((value, step) => [stepX(step), valueY(value)]))} stroke={INK[model]} strokeWidth="2" strokeDasharray={DASH[model]} fill="none" />
          {values.map((value, step) => <circle key={step} cx={stepX(step)} cy={valueY(value)} r={step === selected ? 5 : 2.6} stroke={step === selected ? 'var(--bg)' : 'none'} />)}
          <text x={stepX(last) + 10} y={valueY(values[last]) + 4}>{model === 'flux' ? 'FLUX' : 'π0.5'}</text>
          <text x={stepX(selected) + (selected > last / 2 ? -9 : 9)} y={valueY(values[selected]) + (model === 'pi' ? -9 : 17)}
            fontWeight="600" textAnchor={selected > last / 2 ? 'end' : 'start'} stroke="var(--bg)" strokeWidth="4" paintOrder="stroke">
            {fmt.rad(values[selected])}
          </text>
        </g>;
      })}
    </svg>
    <Slider label="Inspect a plan step" min={0} max={last} value={selected} onChange={setSelected} format={step => `Step ${step} · ${fmt.s(step)} ahead`} />
    <div className="demo-caption">{control}<p className="tnum" aria-live={playing ? 'off' : 'polite'}>Two seeds, same input: <b className="c-flux">FLUX {fmt.rad(d.seed.flux[selected])} rad</b> · <b className="c-pi">π0.5 {fmt.rad(d.seed.pi[selected])} rad</b></p></div>
  </div>;
}

export function ModelPaths() {
  const updates = Number(v.passes_p);
  const { value: frame, control, reduced, playing, progress } = usePlayback(
    Array.from({ length: updates + 3 }, (_, index) => index),
    index => index < 2 || index === updates + 2 ? 2900 : index === updates + 1 ? 1000 : 350);
  const phase = frame < 2 ? frame : frame === updates + 2 ? 3 : 2;
  const highlight = playing || !reduced;
  return <div className="model-paths">
    {(['flux', 'pi'] as const).map(model => {
      const flux = model === 'flux';
      const count = flux ? d.fsteps : d.psteps;
      const passes = Number(flux ? v.passes_f : v.passes_p);
      const active = highlight && (phase < 2) === flux;
      const completed = active && phase === 2 ? frame - 1 : passes;
      return <div className="model-row" key={model} style={{ color: INK[model] }}>
        <b>{flux ? 'FLUX 3 Action' : 'π0.5'}</b>
        <div className={active && phase % 2 === 0 ? 'focus-stage' : ''}><span>{flux ? 'Video and actions together' : 'Encode scene and instruction once'}</span>
          {active && phase === 0 && progress}
          <div className="updates">{Array.from({ length: passes }, (_, index) => <i key={index} style={{ opacity: index < completed ? 1 : .15 }} />)}</div>
          <small className="tnum">{active && phase === 2 ? `Update ${completed} of ${passes}` : `${passes} ${flux ? 'sampling step' : 'action updates'}`}</small>
        </div>
        <div className={active && phase % 2 === 1 ? 'focus-stage' : ''}><span>{count} commands</span>
          {active && phase % 2 === 1 && progress}
          <div className="command-strip"><Cells n={count} cols={d.fsteps} who={model} /></div>
          <small>{fmt.s(count)} of motion</small>
        </div>
      </div>;
    })}
    <div className="demo-caption">{control}<p>{[
      'FLUX updates video and actions together in one sampling step.',
      `That single update gives FLUX a whole plan: ${d.fsteps} commands.`,
      `π0.5 reuses one view of the scene across ${v.passes_p} action updates.`,
      `Those updates refine one plan of ${d.psteps} commands, not ${v.passes_p} separate plans.`,
    ][phase]}</p></div>
  </div>;
}

export function Timing() {
  const { value: latency, select: setLatency, control, running, playing, reduced } = usePlayback([75, 100, 175], 7500);
  const motion = 200;
  const headStart = motion / 2;
  const moveEnd = latency + motion;
  const [time, setTime] = useState(0);
  const elapsed = useRef(0);
  useEffect(() => {
    elapsed.current = 0;
    setTime(0);
  }, [latency]);
  useEffect(() => {
    if (!running || reduced) return;
    const started = performance.now() - elapsed.current;
    let request = 0;
    function tick(now: number) {
      elapsed.current = Math.max(0, now - started);
      setTime(Math.min(2 * moveEnd, Math.floor(2 * moveEnd * elapsed.current / 6500)));
      if (elapsed.current < 6500) request = requestAnimationFrame(tick);
    }
    request = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(request);
  }, [running, reduced, moveEnd]);
  const cursor = reduced || (!playing && time === 0) ? moveEnd : time;
  const scale = (ms: number) => `${100 * ms / 900}%`;
  return <div className="timing" data-running={running}>
    <Slider label="Time to compute each plan" value={latency} min={50} max={250} step={5} onChange={setLatency} format={value => `${value} ms`} />
    {['Wait for each plan', 'Plan while moving'].map((label, index) => {
      const nextCall = moveEnd - (index ? headStart : 0);
      const wait = Math.max(0, nextCall + latency - moveEnd);
      const segments = [
        { kind: 'plan', number: 1, start: 0, length: latency },
        { kind: 'plan', number: 2, start: nextCall, length: latency },
        { kind: 'move', number: 1, start: latency, length: motion },
        { kind: 'move', number: 2, start: moveEnd + wait, length: motion },
        { kind: 'wait', number: null, start: moveEnd, length: wait },
      ].map(segment => ({ ...segment, active: cursor >= segment.start && cursor < segment.start + segment.length }));
      const activity = segments.filter(segment => segment.active).map(({ kind, number }) =>
        kind === 'wait' ? 'Arm waiting' : kind === 'plan' ? `Computing plan ${number}` : `Running move ${number}`);
      return <div className="schedule" key={label}>
        <div><b>{label}</b><span className="time-activity">{activity.join(' · ') || 'Done'}</span><span className="tnum">{wait} ms wait</span></div>
        <div className="timing-track" aria-hidden="true">
          {segments.map(({ kind, number, start, length, active }) => length > 0 &&
            <span key={`${kind}${number}`} className={`time-${kind}`} data-active={active}
              style={{ left: scale(start), width: scale(length) }}>{number}</span>)}
          <i className="time-cursor" style={{ left: scale(cursor) }} />
        </div>
      </div>;
    })}
    <div className="time-key"><span>Plan</span><span>Move</span><span>Wait</span><span className="tnum">Time: {cursor} ms</span></div>
    <div className="demo-caption">{control}<p aria-live={playing ? 'off' : 'polite'}>In the lower timeline, the second call starts {headStart} ms before the first motion ends. {latency <= headStart
      ? `It finishes ${latency === headStart ? 'just in time' : `${headStart - latency} ms early`}, so the arm keeps moving.`
      : `It takes ${latency} ms, so the arm still waits ${latency - headStart} ms.`} Both schedules spend {2 * latency} ms computing.</p></div>
  </div>;
}

export function MovingCup() {
  const scenes = [
    'The camera sees the cup. The plan ends at its center.',
    'The cup moves. The old plan still points to the dashed circle.',
    'The arm follows the original commands toward the old target.',
    'The marker misses. Seeing the change didn’t change the commands.',
    'Start again from the same pose. This time the policy replans using the new image.',
    'The new commands steer the marker toward the cup’s new position.',
    'The marker reaches the cup. Replanning changed where the arm went.',
  ];
  const { value: scene, select, playing, running, reduced, control, motion } = usePlayback(
    scenes.map((_, index) => index), frame => frame === 2 || frame === 5 ? 3000 : 4000);
  const guided = scene >= 0 && (playing || !reduced);
  const [manualCup, setCup] = useState(137);
  const [manualTarget, setTarget] = useState(47);
  const [shift, setShift] = useState(0);
  const shiftElapsed = useRef(0);
  useEffect(() => {
    if (scene !== 1) {
      shiftElapsed.current = 0;
      setShift(0);
      return;
    }
    if (!running || reduced) return;
    const started = performance.now() - shiftElapsed.current;
    let request = 0;
    function tick(now: number) {
      shiftElapsed.current = Math.max(0, now - started);
      const progress = Math.min(1, shiftElapsed.current / 1500);
      setShift(Math.round(45 * (1 - Math.cos(Math.PI * progress))));
      if (progress < 1) request = requestAnimationFrame(tick);
    }
    request = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(request);
  }, [scene, running, reduced]);
  const cup = !guided ? manualCup : scene === 0 ? 47 : scene === 1 && !reduced ? 47 + shift : 137;
  const target = guided ? (scene < 4 ? 47 : 137) : manualTarget;
  const [attempt, setAttempt] = useState(0);
  const [ran, setRan] = useState(false);
  const path = `M64 92Q140 ${target} 270 ${target}`;
  const radius = 17;
  const distance = Math.abs(cup - target);
  const miss = distance > radius;
  const offset = `${(distance / radius).toFixed(2)} ${distance === radius ? 'radius' : 'radii'}`;
  const description = guided ? scenes[scene] : ran ? (miss ? 'The marker missed. Replan from the new view, then run the new plan.' : 'The marker reached the cup. Try moving it a little without replanning.')
    : cup === target ? 'The plan aims at the center of the cup. Run it, or move the cup before the robot starts.'
    : miss ? 'The old target is outside the cup. A camera image alone doesn’t update the commands. Try replanning.'
    : distance === radius ? 'The target is exactly on the inner rim. Move the cup any farther and the marker will miss.'
    : 'The cup moved a little, but the target still falls inside its rim. A stale plan can still work.';
  function startOver() {
    select(-1);
    setCup(cup);
    setTarget(target);
    setAttempt(0);
    setRan(false);
  }
  function moveCup(value: number) {
    startOver();
    setCup(value);
  }
  function runPlan() {
    startOver();
    setAttempt(attempt + 1);
    if (reduced) setRan(true);
  }
  const moving = guided ? scene === 2 || scene === 5 : attempt > 0 && !ran;
  const finished = guided ? scene === 3 || scene === 6 : ran;
  const planning = guided && !reduced && (scene === 0 || scene === 4);
  return <div className="moving-cup" data-running={running}>
    <svg viewBox="0 0 332 184" role="img" aria-label={`${description} Target offset: ${offset} from center. The rim is at one radius.`}
      onPointerDown={event => event.currentTarget.setPointerCapture(event.pointerId)}
      onPointerMove={event => {
        if (!event.currentTarget.hasPointerCapture(event.pointerId)) return;
        const bounds = event.currentTarget.getBoundingClientRect();
        moveCup(Math.round(Math.max(47, Math.min(137, (event.clientY - bounds.top) * 184 / bounds.height))));
      }}>
      <rect x="6" y="2" width="320" height="180" rx="8" fill="var(--surface)" stroke="var(--line-2)" />
      {cup !== target && <circle cx="270" cy={target} r="22" stroke="var(--ink-3)" strokeDasharray="4 4" fill="none" />}
      <g stroke={teal} strokeWidth="2" transform={`translate(270 ${cup})`}>
        <circle r="22" fill="var(--c-teal-wash)" /><circle r={radius} fill="none" />
        <path d="M-4 0h8M0 -4v8" />
      </g>
      {distance > 0 && <g fill="none">
        <path d={`M270 ${target}H309M270 ${cup}H309`} stroke="var(--ink-3)" strokeDasharray="2 3" />
        <path d={`M303 ${target}h12m-6 0V${cup}m-6 0h12`} stroke={miss ? rose : teal} strokeWidth="2" />
      </g>}
      <path d={path} fill="none" stroke={violet} strokeWidth="2" opacity={planning ? .3 : 1} />
      {planning && <path className="stage-trace" style={motion} pathLength="1" d={path} fill="none" stroke={violet} strokeWidth="2" />}
      <circle cx="270" cy={target} r="5" fill={violet} />
      <circle key={guided ? 'guide' : attempt} className={moving ? (guided ? 'follow-plan guided-motion' : 'follow-plan') : ''}
        onAnimationEnd={() => { if (!guided) setRan(true); }} r="6" fill={rose} stroke="var(--bg)" strokeWidth="1.5"
        style={{ offsetPath: `path('${path}')`, offsetDistance: finished || (moving && reduced) ? '100%' : '0%' }} />
      <g fontSize="12" fill="var(--ink-2)">
        <text x="20" y="24">Target from center</text>
        <text x="20" y="44" className="tnum" fontSize="16" fontWeight="600" fill={miss ? 'var(--bad)' : 'var(--good)'}>{offset}</text>
        <text x="20" y="61">Inner rim: 1 radius</text>
        <text x="64" y="116" textAnchor="middle">{finished || moving ? 'Start' : 'Marker'}</text>
        <text x="270" y={cup + (cup >= target ? 36 : -29)} textAnchor="middle">Cup</text>
        {miss && <text x="270" y={target + (cup >= target ? -29 : 36)} textAnchor="middle">Old target</text>}
      </g>
    </svg>
    <div>
      <Slider label="Move the cup" min={47} max={137} value={cup} onChange={moveCup} format={value => value === target ? 'On target' : miss ? 'Miss' : distance === radius ? 'On rim' : 'Inside rim'} />
      <div className="cup-actions">
        <button className="btn" type="button" onClick={runPlan}>Run plan</button>
        <button className="btn" type="button" disabled={cup === target} onClick={() => { startOver(); setTarget(cup); }}>Replan</button>
        <button className="btn" type="button" onClick={() => { moveCup(137); setTarget(47); }}>Reset</button>
      </div>
      <div className="demo-caption">{control}<p aria-live={playing ? 'off' : 'polite'}>{description}</p></div>
    </div>
  </div>;
}
