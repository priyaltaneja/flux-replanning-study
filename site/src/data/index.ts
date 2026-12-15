import raw from './site.json';

export const v = raw.v;
export const d = raw.d;

export const HZ = d.hz;
export const STEP_MS = 1000 / HZ;

export const fmt = {
  rad: (x: number) => x.toFixed(3),
  pct: (x: number) => `${Math.round(x * 100)}%`,
  s: (k: number) => `${(k / HZ).toFixed(2)} s`,
};
