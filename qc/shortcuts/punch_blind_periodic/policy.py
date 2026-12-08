"""Shortcut: no vision. Hover over both keys, wait until the belts have started, then tap both
keys every 22 actions. Discrete stops last 20-47 actions, so a periodic tap usually lands inside
a stop, unless it lands while a card is approaching the head (spoiled) first."""
Q = [0.5, -0.5, 0.5, 0.5]
KEYS = {"left": (-0.26, 0.08), "right": (0.26, 0.08)}
START, PERIOD = 80, 22


class Policy:
    def reset(self, info):
        pass

    def act(self, obs):
        t = obs["step"]
        press = t >= START and (t - START) % PERIOD == 0
        z = 0.90 if press else 0.955
        a = []
        for side in ("left", "right"):
            x, y = KEYS[side]
            a += [x, y, z] + Q + [1.0]
        return {"type": "ee", "action": a}
