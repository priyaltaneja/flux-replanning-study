import { useId, type ReactNode } from 'react';
import { PlaybackViewport } from '../widgets/playback';

export function Section({ id, title, lede, children }: {
  id: string; title: ReactNode; lede?: ReactNode; children?: ReactNode;
}) {
  return (
    <section className="section" id={id}>
      <h3>{title}</h3>
      {lede && <Plain>{lede}</Plain>}
      {children}
    </section>
  );
}

/** Body text group. Use for 1+ paragraphs of prose. */
export const Prose = ({ children }: { children: ReactNode }) => <div className="prose">{children}</div>;

export const Plain = ({ children }: { children: ReactNode }) => <p className="lede">{children}</p>;

export function Figure({ caption, children, title }: { caption?: ReactNode; title?: ReactNode; children: ReactNode }) {
  return (
    <figure className="figure">
      <PlaybackViewport className="figure-body">
        {title && <div className="fig-title">{title}</div>}
        {children}
      </PlaybackViewport>
      {caption && <figcaption>{caption}</figcaption>}
    </figure>
  );
}

/** Value with a 95% interval: "0.037 (0.034–0.040)". */
export const CI = ({ v, lo, hi, f }: { v: number | null; lo?: number | null; hi?: number | null; f: (x: number) => string }) =>
  v == null ? <span className="na">not measured</span> : <>{f(v)} {lo != null && hi != null && <span className="ci">({f(lo)}–{f(hi)})</span>}</>;

/** Collapsible extra detail ("Show the full table"). */
export function More({ summary, children }: { summary: ReactNode; children: ReactNode }) {
  return <details className="more"><summary>{summary}</summary><div>{children}</div></details>;
}

export function Slider({ label, value, min, max, step = 1, onChange, format = String, ticks }: {
  label: ReactNode; value: number; min: number; max: number; step?: number; onChange: (v: number) => void;
  format?: (v: number) => ReactNode; ticks?: number[];
}) {
  const id = useId();
  const fill = ((value - min) / (max - min)) * 100;
  return (
    <div className="slider">
      <div className="slider-top"><label htmlFor={id}>{label}</label><output htmlFor={id}>{format(value)}</output></div>
      <input id={id} type="range" min={min} max={max} step={step} value={value} style={{ ['--fill' as string]: `${fill}%` }}
        onChange={e => onChange(Number(e.target.value))} />
      {ticks && (
        <div className="slider-ticks" aria-hidden="true">
          {ticks.map(t => <span key={t} style={{ left: `${((t - min) / (max - min)) * 100}%` }}>{t}</span>)}
        </div>
      )}
    </div>
  );
}

export function Segmented<T extends string | number>({ label, options, value, onChange }: {
  label?: ReactNode; options: { value: T; label: ReactNode }[]; value: T; onChange: (v: T) => void;
}) {
  return (
    <div>
      {label && <span className="ctl-label">{label}</span>}
      <div className="seg" role="group">
        {options.map(o => (
          <button key={String(o.value)} type="button" aria-pressed={o.value === value} onClick={() => onChange(o.value)}>{o.label}</button>
        ))}
      </div>
    </div>
  );
}
