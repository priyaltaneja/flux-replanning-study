import numpy as np

DELTAS = (-6, -3, 1, 3, 6, 30)


def anchors(state, ranges):
    times = sorted({time for start, end in ranges
                    for time in range(max(start, 0)+30, min(end, len(state))-38)})
    motion = {time: np.linalg.norm(state[time+6, :7] - state[time-6, :7]) for time in times}
    transitions = np.flatnonzero(np.diff(state[:, 7] >= .5)) + 1
    chosen = []
    for slot in range(10):
        def priority(time):
            if not slot and len(transitions):
                return min(abs(transitions-time)), -motion[time]
            return -motion[time] if slot < 5 else motion[time]

        for time in sorted(times, key=priority):
            remaining = [other for other in times if abs(other-time) >= 33]
            last, capacity = -33, 0
            for other in remaining:
                if other >= last + 33:
                    last, capacity = other, capacity + 1
            if capacity >= 9-slot:
                chosen.append((time, 'moving' if slot < 5 else 'static'))
                times = remaining
                break
        else:
            return []
    return chosen


def grid(now):
    for offset in (0, *DELTAS):
        yield now-offset, now-offset, 0, 'clean', 0
    yield now, now, 0, 'clean', 1
    for delta in DELTAS:
        kind = 'ahead' if delta < 0 else 'frozen' if delta == 30 else 'lag'
        yield now-delta, now, delta, kind, 0


def deviation(actions, clean):
    diff = (actions-clean)[..., :7]
    return np.abs(diff).max(), np.sqrt(np.mean(diff**2))


def alpha(actions, clean, shifted):
    axis = (shifted-clean)[..., :7].flatten()
    return (actions-clean)[..., :7].flatten() @ axis / (axis @ axis) if axis.any() else np.nan


def jump(actions, state):
    return 15 * np.abs(actions[0, :7]-state[:7]).max()
