import numpy as np

DELTAS = (-6, -3, 1, 3, 6, 30)  # camera lag in frames at 15 Hz; negative = image ahead of state
SPACING = 33


def capacity(times):
    """How many anchors still fit in sorted `times` at SPACING."""
    last, count = -SPACING, 0
    for time in times:
        if time >= last + SPACING:
            last, count = time, count + 1
    return count


def anchors(state, ranges):
    """Ten (time, stratum) anchors per episode: five moving, then five static; [] if they don't fit."""
    # Every anchor needs 30 frames behind it (frozen stream) and 6 + 33 ahead (image lead + future window).
    times = sorted({time for start, end in ranges
                    for time in range(max(start, 0)+30, min(end, len(state))-38)})
    motion = {time: np.linalg.norm(state[time+6, :7] - state[time-6, :7]) for time in times}
    transitions = np.flatnonzero(np.diff(state[:, 7] >= .5)) + 1

    def priority(slot):
        if slot == 0 and len(transitions):  # one moving anchor sits on a gripper open/close
            return lambda time: (min(abs(transitions-time)), -motion[time])
        if slot < 5:
            return lambda time: -motion[time]
        return lambda time: motion[time]

    chosen = []
    for slot in range(10):
        for time in sorted(times, key=priority(slot)):
            remaining = [other for other in times if abs(other-time) >= SPACING]
            if capacity(remaining) >= 9-slot:  # never take an anchor that crowds out the later slots
                chosen.append((time, 'moving' if slot < 5 else 'static'))
                times = remaining
                break
        else:
            return []
    return chosen


def grid(now):
    """The 14 predictions per anchor as (image time, state time, delta, kind, seed)."""
    for offset in (0, *DELTAS):  # aligned references at every image time, for alpha
        yield now-offset, now-offset, 0, 'clean', 0
    yield now, now, 0, 'clean', 1  # same inputs, new seed: the deviation the policy shows with no fault
    for delta in DELTAS:
        kind = 'ahead' if delta < 0 else 'frozen' if delta == 30 else 'lag'
        yield now-delta, now, delta, kind, 0  # state is fresh; the camera shows what it saw delta frames ago


def deviation(actions, clean):
    diff = (actions-clean)[..., :7]
    return np.abs(diff).max(), np.sqrt(np.mean(diff**2))


def alpha(actions, clean, shifted):
    """Fraction of the way from the clean command to the command the policy gives at image time."""
    axis = (shifted-clean)[..., :7].flatten()
    return (actions-clean)[..., :7].flatten() @ axis / (axis @ axis) if axis.any() else np.nan


def jump(actions, state):
    return 15 * np.abs(actions[0, :7]-state[:7]).max()
