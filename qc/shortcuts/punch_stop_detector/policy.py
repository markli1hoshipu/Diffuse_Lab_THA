"""Plausible mistake: tap both keys whenever the belts come to a stop after moving.

In the stop-per-card modes (default, opt1) the belts stop exactly when a card is under the heads,
so this solves default and most opt1 episodes. In the continuous modes (opt2, opt1+2) the belts
never stop and it never fires. This is what a controller developed and tested only on the default mode tends to look like.

Belt motion is detected from frame differences over the belt surfaces, located by back-projecting
the depth image to world coordinates. The belts count as moving only after 5 changed frames in a
row: they run for 30+ actions between stops, while the arms' own shadows change a few frames.
"""
import numpy as np

Q = [0.5, -0.5, 0.5, 0.5]
KEYS = {"left": (-0.26, 0.08), "right": (0.26, 0.08)}
HOVER_Z, PRESS_Z = 0.955, 0.90
MOVING_FRAMES = 5


class Policy:
    def reset(self, info):
        self.rays = None
        self.prev = None
        self.moving_run = 0
        self.still_run = 0
        self.armed = False
        self.press_t = -10

    def _belt_mask(self, cam):
        depth = cam["depth"]
        K, E = cam["intrinsic_cv"], cam["extrinsic_cv"]
        if self.rays is None:
            h, w = depth.shape
            u, v = np.meshgrid(np.arange(w), np.arange(h))
            self.rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones((h, w))], -1)
        P = (self.rays * depth[..., None] - E[:, 3]) @ E[:, :3]
        return (np.abs(P[..., 1] + 0.05) < 0.016) & (P[..., 2] > 0.745) & (P[..., 2] < 0.778) \
            & (np.abs(P[..., 0]) > 0.21)

    def act(self, obs):
        cam = obs["cameras"]["head_camera"]
        t = obs["step"]
        # belt-surface pixels in this frame (an arm passing over the belt is excluded by its height)
        mask = self._belt_mask(cam)
        gray = cam["rgb"].astype(np.float32).mean(-1)
        if self.prev is not None:
            both = mask & self.prev[1]
            changed = float(np.mean(np.abs(gray[both] - self.prev[0][both]) > 20)) if both.any() else 0.0
            if changed > 0.01:
                self.moving_run += 1
                self.still_run = 0
                if self.moving_run >= MOVING_FRAMES:
                    self.armed = True
            else:
                self.still_run += 1
                self.moving_run = 0
        self.prev = (gray, mask)
        press = False
        if self.armed and self.still_run >= 1 and t - self.press_t >= 3:
            press, self.press_t, self.armed = True, t, False
        a = []
        for side in ("left", "right"):
            x, y = KEYS[side]
            a += [x, y, PRESS_Z if press else HOVER_Z] + Q + [1.0]
        return {"type": "ee", "action": a}
