import { useEffect, useRef, useState } from 'react';
import { d, STEP_MS } from '../data';
import { Segmented } from '../ui';
import { PlaybackViewport, usePlayback } from './playback';
import './planningTime.css';

type GPU = keyof typeof d.lat;
type Comparison = { commands: number; interval: number };
const gpuOptions = (Object.keys(d.lat) as GPU[]).map(gpu => ({ value: gpu, label: gpu }));
const slowMotion = 12;

function Arm({ progress, waiting }: { progress: number; waiting: boolean }) {
  const wrist = 49 + 56 * progress;
  const height = 49 - 13 * Math.sin(Math.PI * progress);
  const distance = Math.hypot(wrist - 18, height - 67);
  const offset = Math.sqrt(53 ** 2 - (distance / 2) ** 2);
  const elbowX = (18 + wrist) / 2 + (height - 67) * offset / distance;
  const elbowY = (67 + height) / 2 - (wrist - 18) * offset / distance;
  const links = `M18 67 L${elbowX} ${elbowY} L${wrist} ${height}`;
  return <svg viewBox="0 0 128 98" className="run-arm" aria-hidden="true" fill="none" strokeLinecap="round" strokeLinejoin="round">
    <path d="M3 88H125" stroke="var(--line-2)" />
    <path d="M4 87L9 76H27L32 87Z" fill="var(--line-2)" />
    <path d={links} stroke="var(--ink-3)" strokeWidth="12" />
    <path d={links} stroke="var(--ink)" strokeWidth="6" />
    <path d="M94 85H116" stroke="var(--c-teal)" strokeWidth="3" />
    {[[18, 67], [elbowX, elbowY], [wrist, height]].map(([left, top], index) =>
      <circle key={index} cx={left} cy={top} r={index === 2 ? 5 : 7} stroke="var(--surface)" strokeWidth="2"
        fill={waiting ? 'var(--c-violet)' : 'var(--c-teal)'} />)}
    <g transform={`translate(${wrist} ${height})`}>
      <path d="M0 6V13M-11 26V13H11V26" stroke="var(--ink-2)" strokeWidth="3" />
      <rect x="-8" y="17" width="16" height="16" rx="3" fill="var(--pi)" />
      <path d="M-6 19H6" stroke="var(--ink)" opacity=".6" />
    </g>
  </svg>;
}

function Run({ commands, interval, callMs, elapsed, duration }: Comparison & {
  callMs: number; elapsed: number | null; duration: number;
}) {
  const calls = commands / interval;
  const cycle = callMs + interval * STEP_MS;
  const finish = commands * STEP_MS + calls * callMs;
  const pending = elapsed === null;
  const time = elapsed ?? 0;
  const done = time >= finish;
  const active = !pending && !done;
  const round = Math.floor(time / cycle);
  const within = time - round * cycle;
  const waiting = active && within < callMs;
  const moved = done ? commands : round * interval + Math.max(0, within - callMs) / STEP_MS;
  const command = Math.floor(moved) + 1;
  const state = pending ? 'Up next' : done ? 'Finished' : waiting ? `Waiting for plan ${round + 1}` : `Moving · ${command} of ${commands}`;
  return <div className="plan-run" data-active={active}>
    <Arm progress={moved / commands} waiting={waiting} />
    <div className="run-details">
      <div className="run-head">
        <b>K = {interval} · {calls} {calls === 1 ? 'call' : 'calls'}</b>
        <span data-waiting={waiting}>{state}</span>
        <strong>{finish.toFixed(1)} ms total</strong>
      </div>
      <div className="run-line" aria-hidden="true">
        {Array.from({ length: calls }, (_, index) => (
          <div key={index} className="run-cycle" style={{ width: `${100 * cycle / duration}%` }}>
            <div className="run-wait" style={{ flex: callMs }} data-active={waiting && round === index}>
              <svg width="14" height="14" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.5">
                <circle cx="8" cy="8" r="6.5" /><path d="M8 4v4l3 2" />
              </svg>
            </div>
            {Array.from({ length: interval }, (_, step) => {
              const number = index * interval + step + 1;
              return <div key={number} className="run-move" style={{ flex: STEP_MS }}
                data-active={active && !waiting && command === number}>{number}</div>;
            })}
          </div>
        ))}
        {active && <i style={{ left: `${100 * time / duration}%` }} />}
      </div>
    </div>
  </div>;
}

function ComparisonClock({ commands, interval, callMs }: Comparison & { callMs: number }) {
  const firstFinish = commands * STEP_MS + callMs;
  const secondFinish = commands * STEP_MS + callMs * commands / interval;
  const sequenceMs = firstFinish + secondFinish;
  const { value, running, playing, reduced, control } = usePlayback([0, 1], sequenceMs * slowMotion + 1800);
  const [elapsed, setElapsed] = useState(0);
  const accumulated = useRef(0);
  useEffect(() => {
    accumulated.current = 0;
    setElapsed(0);
  }, [value]);
  useEffect(() => {
    if (!running) return;
    const start = performance.now() - accumulated.current;
    let request: number;
    function tick(now: number) {
      accumulated.current = Math.max(0, now - start);
      const time = Math.min(sequenceMs, accumulated.current / slowMotion);
      setElapsed(time);
      if (time < sequenceMs) request = requestAnimationFrame(tick);
    }
    request = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(request);
  }, [running, sequenceMs, value]);
  const time = reduced && !playing && elapsed === 0 ? sequenceMs : elapsed;
  const first = time < firstFinish;
  const finished = time >= sequenceMs;
  const runTime = first ? time : time - firstFinish;
  return <>
    {control}
    <div className="run-key">
      <span>Waiting for FLUX · {callMs.toFixed(2)} ms per call</span>
      <span>Moving · {(commands * STEP_MS).toFixed(0)} ms per run</span>
      <span>{finished ? 'Both runs finished' : `Run ${first ? 1 : 2} of 2 · ${runTime.toFixed(0)} ms`}</span>
    </div>
    <Run commands={commands} interval={commands} callMs={callMs} duration={secondFinish}
      elapsed={Math.min(time, firstFinish)} />
    <Run commands={commands} interval={interval} callMs={callMs} duration={secondFinish}
      elapsed={first ? null : finished ? secondFinish : runTime} />
  </>;
}

export function PlanningTime({ commands, interval }: Comparison) {
  const [gpu, setGpu] = useState<GPU>('H200');
  const callMs = d.lat[gpu].flux;
  const extra = commands / interval - 1;
  return <PlaybackViewport className="planning-time">
    <Segmented label="GPU for FLUX in FP8 · Slow motion" options={gpuOptions} value={gpu} onChange={setGpu} />
    <ComparisonClock key={gpu} commands={commands} interval={interval} callMs={callMs} />
    <div className="run-takeaway" aria-live="polite">
      On the {gpu}, replanning after commands {interval} and {interval * 2} adds <b>{(extra * callMs).toFixed(1)} ms of waiting</b>.
      Both arms still execute {commands} commands.
    </div>
  </PlaybackViewport>;
}
