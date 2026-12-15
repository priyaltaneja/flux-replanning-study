import { createContext, useContext, useEffect, useRef, useState, type ReactNode } from 'react';
import './playback.css';

const PlaybackVisible = createContext(false);

export function PlaybackViewport({ as: Container = 'div', children, ...props }: {
  as?: 'div' | 'figure'; className: string; 'aria-label'?: string; children: ReactNode;
}) {
  const container = useRef<HTMLDivElement>(null);
  const [visible, setVisible] = useState(false);
  const [visit, setVisit] = useState(0);

  useEffect(() => {
    const panel = container.current;
    if (!panel?.querySelector('.playback')) return;
    let started = false;
    let observer: IntersectionObserver;
    const updateVisibility = () => setVisible(started && !document.hidden);
    const observe = () => {
      observer?.disconnect();
      const header = document.querySelector('.topbar')?.getBoundingClientRect().height ?? 0;
      const available = Math.max(1, window.innerHeight - header);
      const height = panel.getBoundingClientRect().height;
      const threshold = height > available ? .95 * available / height : 1;
      observer = new IntersectionObserver(([entry]) => {
        if (!entry.isIntersecting && started) {
          started = false;
          setVisit(previous => previous + 1);
        } else if (entry.intersectionRatio >= threshold) {
          started = true;
        }
        updateVisibility();
      }, { rootMargin: `-${header}px 0px 0px`, threshold: [0, threshold] });
      observer.observe(panel);
    };
    const resize = new ResizeObserver(observe);
    resize.observe(panel);
    window.addEventListener('resize', observe);
    document.addEventListener('visibilitychange', updateVisibility);
    return () => {
      resize.disconnect();
      observer?.disconnect();
      window.removeEventListener('resize', observe);
      document.removeEventListener('visibilitychange', updateVisibility);
    };
  }, []);

  return <Container ref={container} {...props}>
    <PlaybackVisible.Provider key={visit} value={visible}>{children}</PlaybackVisible.Provider>
  </Container>;
}

export function usePlaybackVisible() {
  return useContext(PlaybackVisible);
}

export function PlaybackButton({ playing, onClick }: {
  playing: boolean; onClick: () => void;
}) {
  const label = playing ? 'Pause animation' : 'Play animation';
  return <button type="button" className="playback" onClick={onClick} aria-label={label} title={label}>
    <svg width="14" height="14" viewBox="0 0 12 12" fill="currentColor" aria-hidden="true">
      <path d={playing ? 'M2 1h3v10H2zM7 1h3v10H7z' : 'M2 1l9 5-9 5z'} />
    </svg>
  </button>;
}

export function usePlayback(frames: readonly number[], duration: number | ((frame: number) => number), initial: number | 'summary' = frames[0]) {
  const visible = usePlaybackVisible();
  const [reduced, setReduced] = useState(() => matchMedia('(prefers-reduced-motion: reduce)').matches);
  const [playing, setPlaying] = useState(!reduced);
  const [value, setValue] = useState(() => initial === 'summary' ? frames[reduced ? frames.length - 1 : 0] : initial);
  const elapsed = useRef(0);
  const running = playing && visible;
  const delay = typeof duration === 'number' ? duration : duration(value);
  const next = frames[(frames.indexOf(value) + 1) % frames.length];

  useEffect(() => {
    const preference = matchMedia('(prefers-reduced-motion: reduce)');
    const updateMotion = () => {
      setReduced(preference.matches);
      if (preference.matches) setPlaying(false);
    };
    preference.addEventListener('change', updateMotion);
    return () => preference.removeEventListener('change', updateMotion);
  }, []);

  useEffect(() => { elapsed.current = 0; }, [value]);
  useEffect(() => {
    if (!running) return;
    const started = performance.now();
    const timer = window.setTimeout(() => setValue(next), delay - elapsed.current);
    return () => {
      window.clearTimeout(timer);
      elapsed.current += performance.now() - started;
    };
  }, [running, delay, next, value]);

  function select(frame: number, continuePlaying = false) {
    setPlaying(continuePlaying);
    setValue(frame);
  }

  function toggle() {
    if (!playing && !frames.includes(value)) setValue(frames[0]);
    setPlaying(!playing);
  }

  const control = <PlaybackButton playing={playing} onClick={toggle} />;
  const motion = { animationDuration: `${delay}ms`, animationPlayState: running ? 'running' : 'paused' } as const;
  function progressFor(step: number, count: number) {
    return !reduced && <i key={value} className="stage-progress" aria-hidden="true">
      <svg width="100%" height="100%" fill="none">
        <rect x="1" y="1" pathLength="1" style={{ ...motion, animationDuration: `${delay * count}ms`, animationDelay: `${-delay * step}ms` }} />
      </svg>
    </i>;
  }
  const highlight = !reduced && <i key={value} className="stage-highlight" aria-hidden="true" style={motion} />;
  return { value, select, playing, running, reduced, control, toggle, motion, progress: progressFor(0, 1), progressFor, highlight };
}
