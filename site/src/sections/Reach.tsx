import { useEffect, useRef, useState } from 'react';
import { PlaybackViewport, usePlayback } from '../widgets/playback';

const positions = [282, 392];
const duration = 6200;
const violet = 'var(--c-violet)';
const teal = 'var(--c-teal)';

function ease(progress: number) {
  return (1 - Math.cos(Math.PI * Math.min(1, Math.max(0, progress)))) / 2;
}

function Arm({ left, tip }: { left: number; tip: number }) {
  const wrist = tip - 94;
  const distance = Math.hypot(left - 92, wrist - 216);
  const direction = Math.atan2(wrist - 216, left - 92);
  const bend = Math.acos(distance / 340);
  const elbowX = 92 + Math.cos(direction - bend) * 170;
  const elbowY = 216 + Math.sin(direction - bend) * 170;
  return <g stroke={violet} strokeLinejoin="round">
    <g fill="url(#reach-metal)">
      <path d="M58 293L68 214H116L126 293Z" />
      <path d="M48 309V297Q48 288 92 288T136 297V309Q92 320 48 309Z" />
      <ellipse cx="92" cy="297" rx="44" ry="8" />
      <path d="M66 261Q92 267 118 261M64 268Q92 274 120 268" fill="none" />
    </g>
    {[direction - bend, direction + bend].map((angle, index) => (
      <g key={index} transform={`translate(${index ? elbowX : 92} ${index ? elbowY : 216}) rotate(${angle * 180 / Math.PI})`}>
        <path d="M0 -20Q28 -25 44 -20L146 -13H170V13H146L44 20Q28 25 0 20Z" fill="url(#reach-link)" />
        <path d="M45 -20V20M51 -19V19M135 -14V14M140 -13V13" opacity=".6" />
        <path d="M60 -11L127 -8" strokeWidth="2" opacity=".75" />
      </g>
    ))}
    <g transform={`translate(${left} ${wrist})`}>
      <rect x="-5" y="36" width="10" height="54" rx="3" fill={violet} />
      <path d="M-4 88L0 94L4 88" fill={violet} />
      <path d="M-5 73H5M-5 78H5" stroke="var(--bg)" />
      <path d="M-15 0H15V21L22 27V36H-22V27L-15 21Z" fill="url(#reach-metal)" />
      <path d="M-15 21H15M-20 29H20" />
      <path d="M-15 36V49L-8 56V62M15 36V49L8 56V62" fill="none" strokeWidth="5" />
    </g>
    {[[92, 216, 26], [elbowX, elbowY, 23], [left, wrist, 18]].map(([centerX, centerY, radius], index) => (
      <g key={index} transform={`translate(${centerX} ${centerY})`}>
        <circle r={radius} fill="url(#reach-metal)" />
        <circle r={radius * .74} fill="var(--c-violet-wash)" />
        <circle r={radius * .54} fill="none" strokeDasharray="1 4" strokeWidth="3" />
        <circle r={radius * .23} fill={violet} />
      </g>
    ))}
  </g>;
}

export function Reach() {
  return <PlaybackViewport as="figure" className="reach" aria-label="Illustration of a robot adjusting its reach when a cup moves">
    <ReachScene />
  </PlaybackViewport>;
}

function ReachScene() {
  const { value: side, select, control, playing, running, reduced } = usePlayback([0, 1], duration);
  const target = positions[side];
  const previous = positions[1 - side];
  const [pose, setPose] = useState({ cup: reduced ? target : previous, arm: previous, tip: 209 });
  const motion = useRef({ side, start: pose, elapsed: 0 });

  useEffect(() => {
    if (motion.current.side !== side) {
      motion.current = { side, start: pose, elapsed: 0 };
    }
    if (!running) return;
    const movement = motion.current;
    const startTime = performance.now() - movement.elapsed;
    const start = movement.start;
    const lift = start.tip > 230 ? 500 : 0;
    let request: number;
    function animate(now: number) {
      movement.elapsed = Math.max(0, now - startTime);
      const time = movement.elapsed - lift;
      const sweep = ease((time - 1300) / 2000);
      const dip = ease((time - 3250) / 850) - ease((time - 4600) / 900);
      setPose({
        cup: start.cup + (target - start.cup) * ease(time / 900),
        arm: start.arm + (target - start.arm) * sweep,
        tip: start.tip + (209 - start.tip) * ease(movement.elapsed / 500) - 38 * Math.sin(sweep * Math.PI) + 62 * dip,
      });
      if (time < 5500) request = requestAnimationFrame(animate);
    }
    request = requestAnimationFrame(animate);
    return () => cancelAnimationFrame(request);
  }, [running, side, target]);

  function moveCup() {
    if (!playing) setPose({ cup: previous, arm: target, tip: 209 });
    select(1 - side, playing);
  }

  const { arm, tip, cup } = pose;
  const status = Math.abs(cup - target) > 1 || Math.abs(arm - target) > 108 ? 'Following the old plan'
    : Math.abs(arm - target) > 1 ? 'Replanning the reach' : 'Aligned with the cup';
  return <>
    {control}
    <svg viewBox="0 0 478 344" aria-hidden="true" fill="none">
      <defs>
        <linearGradient id="reach-metal">
          <stop stopColor="var(--c-violet-wash)" /><stop offset=".3" stopColor="var(--reach-lit)" />
          <stop offset=".85" stopColor="var(--c-violet-wash)" /><stop offset="1" stopColor="var(--reach-lit)" />
        </linearGradient>
        <linearGradient id="reach-link" x2="0" y2="1">
          <stop stopColor="var(--reach-lit)" /><stop offset=".45" stopColor="var(--c-violet-wash)" />
          <stop offset=".8" stopColor="var(--raised)" /><stop offset="1" stopColor="var(--reach-lit)" />
        </linearGradient>
        <pattern id="reach-dots" width="18" height="18" patternUnits="userSpaceOnUse">
          <circle cx="9" cy="9" r="1" fill={violet} opacity=".24" />
        </pattern>
        <radialGradient id="reach-fade"><stop offset=".5" stopColor="white" /><stop offset="1" stopColor="white" stopOpacity="0" /></radialGradient>
        <mask id="reach-mask"><rect width="478" height="344" fill="url(#reach-fade)" /></mask>
      </defs>
      <rect width="478" height="344" fill="url(#reach-dots)" mask="url(#reach-mask)" />
      <path d="M16 309H456M42 326H435M82 292H429" stroke="var(--line-2)" strokeWidth=".8" />
      <path d="M282 240V209Q337 133 392 209V240" stroke={violet} strokeWidth="1.5" strokeDasharray="4 5" opacity=".65" />
      <g transform={`translate(${previous} 240)`} stroke="var(--ink-3)" strokeDasharray="4 4" opacity=".65">
        <ellipse rx="30" ry="8" /><path d="M-30 0L-23 63Q0 73 23 63L30 0" />
      </g>
      <Arm left={arm} tip={tip} />
      <g transform={`translate(${cup} 240)`} stroke={teal} strokeWidth="1.6">
        <path d="M-30 0L-23 63Q0 74 23 63L30 0Q0 16 -30 0Z" fill={teal} fillOpacity=".2" />
        <ellipse rx="30" ry="8" fill={teal} fillOpacity=".09" />
        <path d="M-22 12L-17 55" opacity=".75" strokeWidth="3" />
      </g>
    </svg>
    <figcaption>
      <span>{status}</span>
      <button type="button" onClick={moveCup}>
        <svg width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.4" aria-hidden="true"><path d="M1 8H15M5 4L1 8L5 12M11 4L15 8L11 12" /></svg>
        Move the cup
      </button>
    </figcaption>
  </>;
}
