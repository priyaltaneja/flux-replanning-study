import { INK } from './plotkit';

type Comparison = {
  title: string;
  flux: number;
  pi: number;
  maximum: number;
  format: (value: number) => string;
};

export function PairedBars({ groups }: { groups: Comparison[] }) {
  return <div className="paired-bars tnum">
    {groups.map(group => <div key={group.title}>
      <b>{group.title}</b>
      {(['flux', 'pi'] as const).map(model => <div key={model}>
        <span>{model === 'flux' ? 'FLUX' : 'π0.5'}</span>
        <div aria-hidden="true">
          <div style={{ width: `${100 * group[model] / group.maximum}%`, background: INK[model] }} />
        </div>
        <span>{group.format(group[model])}</span>
      </div>)}
    </div>)}
  </div>;
}
