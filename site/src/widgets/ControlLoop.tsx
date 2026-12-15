import { useEffect, useRef, useState, type CSSProperties } from 'react';
import { usePlayback } from './playback';
import './controlLoop.css';

type Pose = { shoulder: number; elbow: number; grip: number };
const poses: Pose[] = [
  { shoulder: 96, elbow: 107, grip: 0 },
  { shoulder: 77, elbow: 118, grip: 0 },
  { shoulder: 77, elbow: 118, grip: 70 },
  { shoulder: 92, elbow: 94, grip: 70 },
  { shoulder: 41, elbow: 24, grip: 70 },
  { shoulder: 43, elbow: 55, grip: 70 },
  { shoulder: 43, elbow: 55, grip: 0 },
];
const joints = [
  { key: 'shoulder', name: 'Shoulder', color: 'var(--c-sky)', max: 120, unit: '°' },
  { key: 'elbow', name: 'Elbow', color: 'var(--c-violet)', max: 140, unit: '°' },
  { key: 'grip', name: 'Grip', color: 'var(--pi)', max: 100, unit: '%' },
] as const;
const actions = ['Reach', 'Grip', 'Lift', 'Align', 'Lower', 'Release'];
const stages = ['Observe', 'Plan', 'Move'];
const frames = Array.from({ length: 14 }, (_, index) => index);
const moveTime = 2200;
const travelTime = moveTime - 200;
const duration = (frame: number) => frame % 7 === 0 ? 2800 : frame % 7 < 4 ? 1800 : moveTime;

function armGeometry(pose: Pose) {
  const shoulder = pose.shoulder * Math.PI / 180;
  const forearm = shoulder - pose.elbow * Math.PI / 180;
  const elbowX = 32 + 92 * Math.cos(shoulder);
  const elbowY = 134 - 92 * Math.sin(shoulder);
  const wristX = elbowX + 96 * Math.cos(forearm);
  const wristY = elbowY - 96 * Math.sin(forearm);
  const gap = 18 - 12 * pose.grip / 70;
  return {
    elbowX, elbowY, wristX, wristY,
    links: `M32 134L${elbowX} ${elbowY}L${wristX} ${wristY}v12`,
    fingers: `M${wristX - gap} ${wristY + 29}v-17h${gap * 2}v17`,
  };
}

function Scene({ pose, target, action, focus, motion, readings }: {
  pose: Pose; target?: Pose; action: number; focus?: 'Marker' | 'Cup'; motion?: CSSProperties; readings?: boolean;
}) {
  const arm = armGeometry(pose);
  const goal = target && armGeometry(target);
  const held = action >= 2;
  const markerX = held ? arm.wristX : 125;
  const drop = action === 5 ? 16 * (1 - pose.grip / 70) : 0;
  const markerY = held ? arm.wristY + 59 + drop : 166;
  return <svg className="arm-scene" viewBox="0 0 252 184" aria-hidden="true" fill="none" strokeLinecap="round" strokeLinejoin="round">
    <path d="M8 166H244" stroke="var(--line-2)" />
    <path d="M12 166l3-9h34l3 9M24 157v-23h16v23" fill="var(--surface-2)" stroke="var(--ink-3)" strokeWidth="2" />
    <ellipse cx="193" cy="129" rx="21" ry="5" fill="var(--c-teal-wash)" stroke="var(--c-teal)" strokeWidth="1.6" />
    {goal && <path d={`${goal.links} ${goal.fingers}`} stroke="var(--ink-3)" strokeWidth="2" strokeDasharray="4 4" />}
    <path d={arm.links} stroke="var(--line-2)" strokeWidth="10" />
    <path d={arm.links} stroke="var(--ink-2)" strokeWidth="4" />
    {[[32, 134], [arm.elbowX, arm.elbowY]].map(([left, top], index) => {
      const joint = joints[index];
      const tracking = target && Math.abs(pose[joint.key] - target[joint.key]) > .5;
      return <g key={joint.key} transform={`translate(${left} ${top})`} fill={joint.color}>
        {tracking && <circle r="14" opacity=".18" />}
        <circle r="8" stroke={joint.color} strokeWidth="2" fill="var(--bg)" /><circle r="3" />
      </g>;
    })}
    <circle cx={arm.wristX} cy={arm.wristY} r="5" fill="var(--surface)" stroke="var(--ink-2)" strokeWidth="2" />
    <g transform={`translate(${markerX} ${markerY})`} stroke="var(--c-rose)" strokeWidth="1.6">
      <rect x="-4" y="-42" width="8" height="42" rx="2" fill="var(--c-rose-wash)" />
      <path d="M-4 -34h8m-8 28h8" />
    </g>
    <path d={arm.fingers} stroke={joints[2].color} strokeWidth="3" />
    <path d="M172 129q21 10 42 0l-4 34q-17 6-34 0Z" stroke="var(--c-teal)" fill="var(--c-teal-wash)" fillOpacity=".78" strokeWidth="1.6" />
    {readings && <g className="arm-values tnum" fontSize="10.5" fontWeight="600" stroke="var(--raised)" strokeWidth="4" paintOrder="stroke">
      <text x="46" y="141" fill={joints[0].color}>{Math.round(pose.shoulder)}°</text>
      <text x={arm.elbowX} y={arm.elbowY - 14} textAnchor="middle" fill={joints[1].color}>{Math.round(pose.elbow)}°</text>
      <text x={arm.wristX + 8} y={arm.wristY - 8} fill={joints[2].color}>{Math.round(pose.grip)}%</text>
    </g>}
    {focus && <g transform={focus === 'Marker' ? 'translate(125 145)' : 'translate(193 145)'}>
      <g className="camera-focus" style={motion} stroke="var(--c-sky)" strokeWidth="1.7">
        <path d="M-21 -28h-9v9m51-9h9v9m-60 38v9h9m42 0h9v-9" />
      </g>
      <text className="camera-label" style={motion} x="0" y="-36" textAnchor="middle" fontSize="11" fontWeight="550" fill="var(--c-sky)">{focus}</text>
    </g>}
  </svg>;
}

function TrackingView({ value: frame, running, playing, reduced, select, toggle, motion }: ReturnType<typeof usePlayback>) {
  const phase = frame % 7;
  const start = frame < 7 ? 0 : 3;
  const moving = phase >= 4;
  const action = start + Math.max(0, (phase - 1) % 3);
  const from = poses[moving ? action : start];
  const target = phase ? poses[action + 1] : undefined;
  const [progress, setProgress] = useState(playing && !reduced ? 0 : 1);
  const elapsed = useRef(progress * travelTime);
  useEffect(() => {
    if (!moving || !running || reduced || elapsed.current >= travelTime) return;
    const startTime = performance.now() - elapsed.current;
    let request = 0;
    function tick(now: number) {
      elapsed.current = Math.max(0, now - startTime);
      setProgress(Math.min(1, elapsed.current / travelTime));
      if (elapsed.current < travelTime) request = requestAnimationFrame(tick);
    }
    request = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(request);
  }, [moving, running, reduced]);
  const fraction = reduced ? 1 : (1 - Math.cos(progress * Math.PI)) / 2;
  const pose = { ...from };
  if (moving && target) {
    for (const { key } of joints) pose[key] += (target[key] - from[key]) * fraction;
  }
  return <div className="tracking-view">
    <button type="button" onClick={toggle} className="arm-playback" aria-label={playing ? 'Pause arm animation' : 'Play arm animation'}>
      <Scene pose={pose} action={moving ? action : start} target={target} focus={phase ? undefined : start ? 'Cup' : 'Marker'} motion={motion} readings />
    </button>
    <div className="joint-panel tnum">
      <div className="motion-steps">{actions.slice(start, start + 3).map((name, index) =>
        <button type="button" key={name} aria-current={phase && start + index === action ? 'step' : undefined}
          onClick={() => select(frame - phase + (moving ? 4 : 1) + index, playing)}>{name}</button>)}
      </div>
      <div className="joint-grid joint-heading"><span>Joint</span><span>Now</span><span>Target</span></div>
      {joints.map(({ key, name, color, unit, max }) => {
        const current = Math.round(pose[key]);
        return <div className="joint-reading" key={key} style={{ color }}>
          <div className="joint-grid"><span>{name}</span><span>{current}{unit}</span>
            <span>{target ? `${target[key]}${unit}` : '—'}</span>
          </div>
          <div className="joint-track" aria-hidden="true">
            <span style={{ width: `${pose[key] / max * 100}%` }} />
            {target && <i style={{ left: `${target[key] / max * 100}%` }} />}
          </div>
        </div>;
      })}
      <div className="track-key">{!phase ? 'The sensors tell us where the arm is now.' : moving
        ? 'Watch each dot move toward its target line.' : 'The dashed outline shows the target pose.'}</div>
    </div>
  </div>;
}

export function ControlLoop() {
  const playback = usePlayback(frames, duration);
  const frame = playback.value;
  const phase = frame % 7;
  const stage = phase === 0 ? 0 : phase < 4 ? 1 : 2;
  const stageProgress = phase === 0 ? playback.progress : playback.progressFor((phase - 1) % 3, 3);
  const place = frame >= 7;
  const caption = [
    'First, the camera has to find the marker.',
    'Reach: shoulder 77°, elbow 118°.',
    'Close the fingers to 70%.',
    'Lift without changing the grip.',
    'The arm reaches for the marker.',
    'Only the fingers move this time.',
    'The grip stays at 70% as the arm lifts.',
    'The arm has the marker. Where’s the cup?',
    'Line up above the cup.',
    'Bend the elbow to lower the marker.',
    'Open the fingers to let go.',
    'The elbow straightens over the cup.',
    'The marker goes below the rim.',
    'The fingers open and the marker drops in.',
  ];
  return <div className="control-loop">
    {playback.control}
    <div className="loop-panel">
      <div className="loop" role="group" aria-label="Control loop stage">
        {stages.map((label, index) => <button key={label} type="button" aria-pressed={stage === index}
          onClick={() => playback.select((place ? 7 : 0) + [0, 1, 4][index], playback.playing)}>
          {label}{stage === index && stageProgress}
        </button>)}
      </div>
      <TrackingView key={frame} {...playback} />
      <div className="loop-step">
        <p aria-live={playback.playing ? 'off' : 'polite'}>{caption[frame]}</p>
      </div>
    </div>
  </div>;
}

export function Demonstration() {
  const { value: current, select, control, playing, progress } = usePlayback([0, 1, 2, 3], 2700);
  return <div className="demo-strip">
    {actions.slice(1, 5).map((name, index) => <button type="button" key={name} aria-pressed={current === index}
      className={index < current ? 'past' : ''} onClick={() => select(index)}>
      <Scene pose={poses[index + 2]} action={index + 2} />
      <span>{name}</span>
      {current === index && progress}
    </button>)}
    <b style={{ gridColumn: current + 1 }}>Input</b>
    {current < 3 && <b style={{ gridColumn: `${current + 2} / -1` }}>Predict</b>}
    <div className="demo-caption">{control}<p aria-live={playing ? 'off' : 'polite'}>{[
      'From this grip, the model predicts three moves: lift, align, lower.',
      'The marker’s up. Next, bring it over the cup.',
      'It’s over the rim. Only the lowering command is left.',
      'The clip ends here. There’s no next command to predict.',
    ][current]}</p></div>
    <div className="demo-targets tnum">
      <b>{current < 3 ? `Next target · ${actions[current + 2]}` : 'Final pose'}</b>
      {joints.map(({ key, color, name, unit }) => <span key={key} style={{ color }}>
        {name} {poses[current + 2][key]}{unit}{current < 3 && ` → ${poses[current + 3][key]}${unit}`}
      </span>)}
    </div>
  </div>;
}
