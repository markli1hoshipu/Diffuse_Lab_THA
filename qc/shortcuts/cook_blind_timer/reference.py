"""Reference controller for cook_meat, from RGB-D and camera calibration only.

Both arms first move up and out to the sides so they do not hide anything from the head camera.
The camera image is then back-projected to world points and three things are found by colour: the raw steak(s) on the board (red), the cook key(s) (green), and the skillet bowl(s)
(dark grey, the bowl centre being the point deepest inside the skillet's footprint). Each steak
is handled by the arm on its side: top-down grasp, carry to the bowl, release, close the gripper
and press the key. While it cooks, doneness is read from the steak's colour, which moves from
raw red toward brown as it cooks; a line fitted to doneness against time predicts when it
reaches the target, and the key is pressed again (latch) or released (hold) at that moment.
"""
import sys

import cv2
import numpy as np

Q_DOWN = [0.5, -0.5, 0.5, 0.5]
TABLE_Z = 0.741
SAFE_Z, GRASP_Z, PLACE_Z = 1.05, 0.92, 0.93
KEY_HOVER_Z, KEY_PRESS_Z = 0.96, 0.90
CLEAR = {"left": [-0.40, -0.28, 1.08], "right": [0.40, -0.28, 1.08]}   # arms out of the camera's view
CLEAR_MAX_STEPS = 12
TARGET = 0.50
F_RAW, F_SLOPE = -91.0, 107.0            # colour feature G-R: raw value and change per unit doneness
DEBUG = False


def log(*a):
    if DEBUG:
        print(*a, file=sys.stderr, flush=True)


class Station:
    def __init__(self, side, steak, bowl, key):
        self.side, self.steak, self.bowl, self.key = side, steak, bowl, key
        self.state, self.t_state = "approach", 0
        self.grip = 1.0
        self.target = [steak[0], steak[1], SAFE_Z]
        self.t_on = None
        self.samples = []
        self.done = False


class Policy:
    def reset(self, info):
        self.hold = str(info.get("scenario", "default")) in ("opt1", "opt1+2")
        self.rays = None
        self.stations = None
        self.t_clear = 0

    # ------------------------------------------------------------ perception
    def _world(self, cam):
        depth = cam["depth"]
        K, E = cam["intrinsic_cv"], cam["extrinsic_cv"]
        if self.rays is None:
            h, w = depth.shape
            u, v = np.meshgrid(np.arange(w), np.arange(h))
            self.rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones((h, w))], -1)
        return (self.rays * depth[..., None] - E[:, 3]) @ E[:, :3]

    @staticmethod
    def _bowl_centre(P, mask, side_sign):
        """Centre of the skillet bowl: the point farthest inside the skillet's top-view footprint."""
        cell = 0.004
        xs, ys = P[..., 0][mask], P[..., 1][mask]
        if xs.size < 50:
            return None
        x0, y0 = xs.min() - 0.02, ys.min() - 0.02
        W = int((xs.max() - x0) / cell) + 6
        H = int((ys.max() - y0) / cell) + 6
        grid = np.zeros((H, W), np.uint8)
        grid[((ys - y0) / cell).astype(int), ((xs - x0) / cell).astype(int)] = 255
        grid = cv2.morphologyEx(grid, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        # fill the bowl interior (the floor can be lighter than the rim)
        cnts, _ = cv2.findContours(grid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return None
        c = max(cnts, key=cv2.contourArea)
        filled = np.zeros_like(grid)
        cv2.drawContours(filled, [c], -1, 255, -1)
        dist = cv2.distanceTransform(filled, cv2.DIST_L2, 5)
        iy, ix = np.unravel_index(int(np.argmax(dist)), dist.shape)
        return np.array([x0 + (ix + 0.5) * cell, y0 + (iy + 0.5) * cell])

    def _perceive(self, obs):
        cam = obs["cameras"]["head_camera"]
        P = self._world(cam)
        rgb = cam["rgb"].astype(np.float32)
        R, G, B = rgb[..., 0], rgb[..., 1], rgb[..., 2]
        above = P[..., 2] > TABLE_Z + 0.004
        red = above & (R > 90) & (R > 1.8 * G) & (R > 1.8 * B)
        green = above & (G > 110) & (G > 1.5 * R) & (G > 1.5 * B)
        grey = above & (np.ptp(rgb, axis=-1) < 30) & (rgb.mean(-1) < 150) & (P[..., 2] < 0.82)
        stations = []
        for side, sgn in (("left", -1.0), ("right", 1.0)):
            on_side = sgn * P[..., 0] > 0.0
            m = red & on_side
            if m.sum() < 30:
                continue
            steak = np.median(P[m], axis=0)
            k = green & on_side
            key = np.median(P[k], axis=0)[:2] if k.sum() >= 10 else np.array([sgn * 0.30, -0.13])
            pan_mask = grey & on_side & (P[..., 1] < steak[1] - 0.06) & (np.abs(P[..., 0]) < 0.30)
            bowl = self._bowl_centre(P, pan_mask, sgn)
            if bowl is None:
                bowl = np.array([sgn * 0.095, -0.058])
            stations.append(Station(side, steak, bowl, key))
            log(f"station {side}: steak={np.round(steak, 3)} bowl={np.round(bowl, 3)} key={np.round(key, 3)}")
        return stations

    def _doneness(self, obs, st):
        cam = obs["cameras"]["head_camera"]
        P = self._world(cam)
        rgb = cam["rgb"].astype(np.float32)
        R, G, B = rgb[..., 0], rgb[..., 1], rgb[..., 2]
        near = np.hypot(P[..., 0] - st.bowl[0], P[..., 1] - st.bowl[1]) < 0.07
        meat = near & (P[..., 2] > 0.752) & (R > 70) & (R - G > 15) & (R - B > 25)
        if meat.sum() < 20:
            return None
        f = float(np.median(G[meat] - R[meat]))
        return (f - F_RAW) / F_SLOPE, f, int(meat.sum())

    # ---------------------------------------------------------------- control
    @staticmethod
    def _reached(ee, target, tol=0.012):
        return float(np.linalg.norm(np.asarray(ee[:3]) - np.asarray(target))) < tol

    def _step_station(self, st, obs):
        ee = obs["endpose"][st.side]
        t = obs["step"]
        st.t_state += 1
        sx, sy = st.steak[0], st.steak[1]
        bx, by = st.bowl
        kx, ky = st.key

        def go(state, target=None, grip=None):
            st.state, st.t_state = state, 0
            if target is not None:
                st.target = list(target)
            if grip is not None:
                st.grip = grip

        s = st.state
        if s == "approach" and self._reached(ee, st.target):
            go("descend", [sx, sy, GRASP_Z])
        elif s == "descend" and (self._reached(ee, st.target, 0.008) or st.t_state > 6):
            go("close", grip=0.0)
        elif s == "close" and st.t_state >= 3:
            go("lift", [sx, sy, SAFE_Z])
        elif s == "lift" and self._reached(ee, st.target):
            go("carry", [bx, by, SAFE_Z])
        elif s == "carry" and self._reached(ee, st.target):
            go("lower", [bx, by, PLACE_Z])
        elif s == "lower" and (self._reached(ee, st.target, 0.008) or st.t_state > 6):
            go("release", grip=1.0)
        elif s == "release" and st.t_state >= 3:
            go("retreat", [bx, by, SAFE_Z])
        elif s == "retreat" and self._reached(ee, st.target, 0.02):
            go("to_key", [kx, ky, KEY_HOVER_Z], grip=0.0)
        elif s == "to_key" and self._reached(ee, st.target):
            go("press_on", [kx, ky, KEY_PRESS_Z])
        elif s == "press_on":
            st.t_on = t if st.t_on is None else st.t_on
            if not self.hold and st.t_state >= 1:
                go("cook", [kx, ky, KEY_HOVER_Z])
            elif self.hold:
                go("cook")
        elif s == "cook":
            est = self._doneness(obs, st)
            if est is not None:
                st.samples.append((t, est[0]))
                log(f"t={t} {st.side} d_col={est[0]:.3f} f={est[1]:.1f} n={est[2]}")
            if self._should_stop(st, t):
                if self.hold:
                    go("finish", [kx, ky, KEY_HOVER_Z])
                else:
                    go("press_off", [kx, ky, KEY_PRESS_Z])
        elif s == "press_off" and st.t_state >= 1:
            go("finish", [kx, ky, KEY_HOVER_Z])

    @staticmethod
    def _should_stop(st, t):
        if len(st.samples) < 4:
            return False
        ts = np.array([x for x, _ in st.samples[-30:]], float)
        ds = np.array([d for _, d in st.samples[-30:]], float)
        # doneness grows linearly while cooking: fit d = a + r t and look one step ahead
        r, a = np.polyfit(ts, ds, 1)
        r = float(np.clip(r, 0.0030, 0.0065))
        d_next = float(np.median(ds[-3:] + r * (t - ts[-3:]))) + r * 1.0
        return d_next >= TARGET

    def act(self, obs):
        if self.stations is None:
            clear = all(self._reached(obs["endpose"][s], CLEAR[s], 0.03) for s in CLEAR)
            if not clear and self.t_clear < CLEAR_MAX_STEPS:
                self.t_clear += 1
                act = []
                for side in ("left", "right"):
                    act += CLEAR[side] + Q_DOWN + [1.0]
                return {"type": "ee", "action": act}
            self.stations = self._perceive(obs)
        targets = {s: (CLEAR[s], 1.0) for s in ("left", "right")}
        for st in self.stations:
            self._step_station(st, obs)
            targets[st.side] = (st.target, st.grip)
        act = []
        for side in ("left", "right"):
            pos, g = targets[side]
            act += list(pos) + Q_DOWN + [g]
        return {"type": "ee", "action": act}
