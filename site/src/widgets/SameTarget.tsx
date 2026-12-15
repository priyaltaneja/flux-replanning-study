import { useState } from 'react';
import { d, fmt } from '../data';
import replay from '../data/replay.json';
import { Segmented } from '../ui';
import { ArmSnapshot } from './ArmFigure';
import { usePlayback } from './playback';
import './replay.css';

const target = replay.frames.at(-1)!;
const earlierFrames = replay.frames.slice(0, -1);
const models = [{ value: 'flux', label: 'FLUX' }, { value: 'pi', label: 'π0.5' }] as const;
const angleScales = replay.recordedCommand.map((recorded, joint) => {
  const angles = replay.frames.flatMap(frame => models.map(model => frame[model.value].command[joint]));
  const low = Math.min(recorded, ...angles);
  const high = Math.max(recorded, ...angles);
  return (angle: number) => high === low ? 50 : 6 + 88 * (angle - low) / (high - low);
});

export function SameTarget() {
  const [model, setModel] = useState<'flux' | 'pi'>('flux');
  const [start, setStart] = useState(earlierFrames[1].frame);
  const [joint, setJoint] = useState(1);
  const recorded = replay.recordedCommand[joint];
  const position = angleScales[joint];
  const reference = position(recorded);
  const older = earlierFrames.find(snapshot => snapshot.frame === start)!;
  const gap = target.frame - start;
  const difference = older[model].error - target[model].error;
  const { value: phase, control, playing, running, select, motion, progress } = usePlayback([0, 1, 2],
    stage => [3600, 3600, 6000][stage], 'summary');
  const closer = Math.abs(older[model].command[joint] - recorded) < Math.abs(target[model].command[joint] - recorded) ? start : target.frame;
  const narration = [
    `At frame ${start}, I ask the model what to do ${gap} frames later, at frame ${target.frame}.`,
    `Now I show it frame ${target.frame} and ask what to do right now.`,
    `The prediction from frame ${closer} was closer on joint ${joint + 1}. Across all seven joints, looking again ${difference > 0 ? 'reduced' : 'increased'} the error by ${fmt.rad(Math.abs(difference))} rad.`,
  ];

  function snapshot(sample: typeof target, index: number) {
    return <div className={`replay-view ${index ? 'fresh' : 'older'}`} data-focus={phase === index}>
      {phase === index && progress}
      <b>Frame {sample.frame}</b>
      <ArmSnapshot state={sample.state} />
      <strong>{index ? 'Predict right now' : `Predict ${gap} frames ahead`}</strong>
    </div>;
  }

  return <div className="replay-panel tnum" data-running={running}>
    {control}
    <div className="replay-views">
      {snapshot(older, 0)}
      <div className="recording-gap">
        <span>{fmt.s(gap)}</span>
        <div aria-hidden="true"><i key={phase} data-moving={phase === 0} style={motion} /></div>
        <span>later</span>
      </div>
      {snapshot(target, 1)}
    </div>
    <p aria-live={playing ? 'off' : 'polite'}>{narration[phase]}</p>
    <div className="prediction-errors">
      <div className="prediction-title">
        <b>How close was each prediction to the person’s command at frame {target.frame}?</b>
        <select aria-label="Joint to compare" value={joint} onChange={event => { setJoint(Number(event.target.value)); if (phase === 2) select(2); }}>
          {replay.recordedCommand.map((_, index) => <option key={index} value={index}>Joint {index + 1}</option>)}
        </select>
      </div>
      <div className="prediction-columns"><span>Joint {joint + 1} prediction</span><span>7-joint error</span></div>
      {[older, target].map((sample, index) => {
        const ready = phase > index;
        const { command, error } = sample[model];
        const predicted = position(command[joint]);
        return <div key={sample.frame} className={`prediction-error ${index ? 'fresh' : 'older'}`}>
          <strong>Frame {sample.frame}</strong>
          <div className="prediction-track">
            {phase === 2 && <>
              {index === 0 && <b className="command-key" style={{ left: `${reference}%`, transform: `translateX(-${reference}%)` }}>
                Person’s command · {fmt.rad(recorded)} rad
              </b>}
              <div style={{ left: `${Math.min(predicted, reference)}%`, width: `${Math.abs(predicted - reference)}%` }} />
              <i style={{ left: `${reference}%` }} />
            </>}
            {ready && <span style={{ left: `${predicted}%` }} />}
          </div>
          <b>{ready ? `${fmt.rad(command[joint])} rad` : '—'}</b>
          <b>{ready ? `${fmt.rad(error)} rad` : '—'}</b>
        </div>;
      })}
    </div>
    <div className="replay-options">
      <Segmented label="Model" value={model} options={[...models]}
        onChange={value => { setModel(value); select(playing ? 0 : 2, playing); }} />
      <Segmented label="First snapshot" value={start} options={earlierFrames.map(({ frame }) => ({ value: frame, label: `Frame ${frame}` }))}
        onChange={frame => { setStart(frame); select(playing ? 0 : 2, playing); }} />
    </div>
  </div>;
}

const averages = d.c2.flux;
const firstOver = (percent: number) => averages.findIndex(mean => mean > percent / 100) + 1;
const percentText = (mean: number) => `${(mean * 100).toFixed(2)}%`;

export function ReplayLimit() {
  const [limit, setLimit] = useState(10);
  const stop = firstOver(limit);
  const counts = Array.from({ length: stop }, (_, index) => index + 1);
  const { value: count, playing, select, control, highlight } = usePlayback(counts, amount => amount === stop ? 7200 : 3200, 'summary');
  const crossed = count === stop;
  const mean = percentText(averages[count - 1]);
  return <div className="replay-panel replay-limit tnum">
    {control}
    <Segmented label="How much extra error would I accept?" value={limit} options={[10, 25].map(value => ({ value, label: `${value}%` }))}
      onChange={value => { setLimit(value); select(playing ? 1 : firstOver(value), playing); }} />
    <div className="limit-table">
      <div><span>Plan used</span><span>Average extra error</span><span>Within {limit}%?</span></div>
      {counts.map(amount => <div key={amount} data-focus={count === amount} data-over={amount === stop}>
        <span>{amount === 1 ? 'First command' : `First ${amount} commands`}</span>
        <b>{percentText(averages[amount - 1])}</b>
        <strong>{amount === stop ? 'No' : 'Yes'}</strong>
        {count === amount && highlight}
      </div>)}
    </div>
    <p aria-live={playing ? 'off' : 'polite'}>{crossed
      ? <>With {count} commands, the average reaches {mean}. That’s over {limit}%, so I’d <b>keep {count - 1} commands</b> and ask again before command {count}.</>
      : count === 1 ? 'The first command is already fresh. Asking again at that same moment wouldn’t give the model a newer view.'
      : `If I keep the first ${count} commands, the average extra error is ${mean}. That’s within ${limit}%, so I try one more.`}</p>
  </div>;
}
