import type { ReactNode } from 'react';

type Who = 'flux' | 'pi';
export const INK = { flux: 'var(--flux)', pi: 'var(--pi)' };
const WASH = { flux: 'var(--flux-wash)', pi: 'var(--pi-wash)' };

function LineSample({ who }: { who: Who }) {
  const dash = who === 'pi' ? '6 4' : undefined;
  return (
    <svg width="22" height="10" aria-hidden="true" style={{ flex: 'none', overflow: 'visible' }}>
      <line x1="1" y1="5" x2="21" y2="5" stroke={INK[who]} strokeWidth="2" strokeDasharray={dash} strokeLinecap="round" />
    </svg>
  );
}

const LABEL_W = 176;

/** One figure row: label in the margin (or above, when narrow) and a track that fills the rest. */
export function MarginRow({ label, children }: { label?: ReactNode; children: ReactNode }) {
  return (
    <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'flex-start', columnGap: 20, rowGap: 4 }}>
      <div style={{ flex: `0 0 ${LABEL_W}px`, minWidth: 0 }}>{label}</div>
      <div style={{ flex: '1 1 340px', minWidth: 0 }}>{children}</div>
    </div>
  );
}

/** Name + one line of detail for a margin label. */
export function RowName({ who, name, sub }: { who?: Who; name: ReactNode; sub?: ReactNode }) {
  return (
    <div style={{ display: 'grid', gap: 1, lineHeight: 1.35 }}>
      <span style={{ display: 'inline-flex', alignItems: 'center', gap: 8, fontSize: 15, fontWeight: 600, color: 'var(--ink)' }}>
        {who && <LineSample who={who} />}{name}
      </span>
      {sub && <span style={{ fontSize: 13, color: 'var(--ink-3)' }} className="tnum">{sub}</span>}
    </div>
  );
}

export function Cells({ n, cols, used = n, who, height = 22 }: {
  n: number; cols: number; used?: number; who: Who; height?: number;
}) {
  const pct = (k: number) => `${(k / cols) * 100}%`;
  const edge = who === 'pi' ? 'dashed' : 'solid';
  return (
    <div style={{ position: 'absolute', inset: 0, height }}>
      {used < n && (
        <div style={{ position: 'absolute', top: 0, height, left: pct(used), width: pct(n - used), boxSizing: 'border-box',
          border: `1px ${edge} var(--line-2)`, borderRadius: 2, transition: 'left .3s, width .15s' }} />
      )}
      {used > 0 && (
        <div style={{ position: 'absolute', top: 0, height, left: 0, width: pct(used), boxSizing: 'border-box', background: WASH[who],
          border: `1.5px ${edge} ${INK[who]}`, borderRadius: 2, transition: 'left .3s, width .15s' }} />
      )}
      {Array.from({ length: n - 1 }, (_, i) => (
        <div key={i} style={{ position: 'absolute', left: pct(i + 1), top: height * 0.3, height: height * 0.4, width: 1,
          background: i + 1 < used ? INK[who] : 'var(--line-2)', opacity: i + 1 < used ? 0.35 : 1, transition: 'left .3s' }} />
      ))}
    </div>
  );
}
