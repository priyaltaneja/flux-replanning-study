import { useLayoutEffect, useRef, useState, type CSSProperties, type ReactNode } from 'react';
import './part3.css';

/* Small helpers for the Part 3 charts. Charts are drawn at the container's real pixel width
   (no viewBox scaling), so text stays 12–13 px on a phone instead of shrinking with the SVG. */

export function useWidth<T extends HTMLElement>(initial = 720): [React.RefObject<T | null>, number] {
  const ref = useRef<T>(null);
  const [w, setW] = useState(initial);
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    const set = () => setW(Math.max(280, Math.round(el.getBoundingClientRect().width)));
    set();
    const ro = new ResizeObserver(set);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  return [ref, w];
}

export type Pt = [number, number];
export const line = (pts: Pt[]) => (pts.length ? 'M' + pts.map(([x, y]) => `${x.toFixed(1)} ${y.toFixed(1)}`).join(' L') : '');
export const band = (up: Pt[], dn: Pt[]) => line([...up, ...dn.slice().reverse()]) + ' Z';

export const DASH = { flux: undefined, pi: '7 5', human: '1.5 5' } as const;
export const INK = { flux: 'var(--flux)', pi: 'var(--pi)', human: 'var(--human)' } as const;

/** Tooltip box positioned in the chart container (uses the site's .tip style). */
export function Tip({ x, y, width, children }: { x: number; y: number; width: number; children: ReactNode }) {
  const left = Math.max(96, Math.min(width - 96, x));
  const style: CSSProperties = { left, top: y };
  return <div className="tip" style={style} role="status">{children}</div>;
}

/** Source tag used in the run guide and tables: a plain muted link, not a badge. */
export function Src({ href, children }: { href?: string; children: ReactNode }) {
  // colour-code the source kind: BFL = violet, openpi = sky, this study = teal
  const label = typeof children === 'string' ? children : '';
  const hue = label.startsWith('BFL') ? 'violet' : label.startsWith('openpi') ? 'sky' : 'teal';
  const dot = <span aria-hidden="true" style={{ display: 'inline-block', width: 6, height: 6, borderRadius: 6, marginRight: 6, verticalAlign: 1, background: `var(--c-${hue})` }} />;
  return href
    ? <a className="p3-src" href={href} target="_blank" rel="noreferrer">{dot}{children}<span aria-hidden="true"> ↗</span></a>
    : <span className="p3-src">{dot}{children}</span>;
}
