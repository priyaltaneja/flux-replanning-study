"""Extract the four snapshots in the replay illustration from the saved model runs."""
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as parquet

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from horizon import error


def snapshots(run):
    table = parquet.read_table(ROOT / 'outputs' / run / 'episode-000000.parquet')
    rows = {}
    for index, frame in enumerate(table['p'].to_pylist()):
        if table['replicate'][index].as_py() == 0 and frame in (47, 51, 55, 59):
            rows[frame] = {key: table[key][index].to_numpy() for key in ('state', 'actions', 'human')}
    return rows


runs = {'flux': snapshots('horizon'), 'pi': snapshots('horizon-pi05')}
target = 59
command = runs['flux'][target]['human'][0, :7]
frames = []
for frame in (47, 51, 55, target):
    state = runs['flux'][frame]['state']
    snapshot = dict(frame=frame, state=state.tolist())
    for model, rows in runs.items():
        row = rows[frame]
        step = target - frame
        np.testing.assert_array_equal(state, row['state'])
        np.testing.assert_array_equal(command, row['human'][step, :7])
        prediction = row['actions'][step, :7]
        snapshot[model] = dict(command=prediction.tolist(), error=float(error(prediction, command)))
    frames.append(snapshot)
print(json.dumps(dict(recordedCommand=command.tolist(), frames=frames), indent=2))
