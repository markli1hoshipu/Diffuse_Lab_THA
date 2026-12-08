"""Reference controller for punch_dual_holes, from RGB-D and camera calibration only.

Both grippers hover over their keys. The head camera is back-projected to world points, and the
cards on each belt are found as bright, raised segments along the belt centre line. Both belts
carry the same card layout at the same speed, so the cards are tracked as one rigid pattern in
"belt coordinates": a card's distance d from its punch head is b - s(t), with b fixed per card
and s(t) the belt travel, re-estimated every step from whichever cards are visible. The punch
heads and the arms hide cards near the heads, so the last stretch to the head is extrapolated
with a belt speed fitted over the last several updates. When the visible cards stop matching the
prediction (long occlusions), the belt travel is re-acquired by searching for the offset that best
aligns the detections with the known card pattern; new cards are only added while tracking is
consistent. Both keys are tapped when the next card is predicted to be under the heads when the key
fires.
"""
import sys

import numpy as np

Q_DOWN = [0.5, -0.5, 0.5, 0.5]           # wxyz, gripper pointing down
KEY_XY = {"left": (-0.26, 0.08), "right": (0.26, 0.08)}
HOVER_Z, PRESS_Z = 0.955, 0.90           # EE height above / pressing the key
BELT_Y, PUNCH_X = -0.05, 0.20
PAGE_HALF = 0.022
TILE_Z = 0.760                           # card top 0.764, belt top 0.756
BIN, D_MIN, D_MAX = 0.002, -0.20, 0.45
LATENCY = 0.75                           # policy steps from press command to key trigger
FIRE_D = 0.006                           # tap when predicted d at trigger falls below this
FIRST_TILE_D = 0.035                     # card 0 always starts here (hidden by the head)
V_WINDOW = 6                             # accepted updates used for the belt speed fit
NEW_GAP = 0.06                           # a detection this far from every known card is a new card
                                         # (cards are at least 0.064 apart)
DEBUG = False


def log(*a):
    if DEBUG:
        print(*a, file=sys.stderr, flush=True)


class Policy:
    def reset(self, info):
        self.rays = None
        self.s = 0.0
        self.v = 0.0
        self.hist = []                       # (step, s) of accepted updates
        self.miss = 0                        # consecutive steps without an accepted update
        self.tiles = [FIRST_TILE_D]
        self.next_idx = 0
        self.press_t = None
        self.t = 0

    # ------------------------------------------------------------ perception
    def _world(self, cam):
        depth = cam["depth"]
        K, E = cam["intrinsic_cv"], cam["extrinsic_cv"]
        if self.rays is None:
            h, w = depth.shape
            u, v = np.meshgrid(np.arange(w), np.arange(h))
            self.rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones((h, w))], -1)
        pc = self.rays * depth[..., None]
        return (pc - E[:, 3]) @ E[:, :3]

    def _labels(self, obs):
        cam = obs["cameras"]["head_camera"]
        P = self._world(cam)
        rgb = cam["rgb"].astype(np.float32)
        band = (np.abs(P[..., 1] - BELT_Y) < 0.016) & (P[..., 2] > 0.745) & (P[..., 2] < 0.778)
        tile = band & (P[..., 2] > TILE_Z) & (rgb.mean(-1) > 110)
        belt = band & ~tile & (P[..., 2] <= TILE_Z)
        nb = int(round((D_MAX - D_MIN) / BIN))
        out = {}
        for side, sgn in (("left", -1.0), ("right", 1.0)):
            d = sgn * (P[..., 0] - sgn * PUNCH_X)
            on_side = (sgn * P[..., 0] > 0.02)
            idx = np.floor((d - D_MIN) / BIN).astype(int)
            ok = on_side & (idx >= 0) & (idx < nb)
            nt = np.bincount(idx[ok & tile], minlength=nb)[:nb]
            nbelt = np.bincount(idx[ok & belt], minlength=nb)[:nb]
            lab = np.full(nb, -1)
            lab[(nbelt >= 2) & (nbelt >= nt)] = 0
            lab[(nt >= 2) & (nt > nbelt)] = 1
            out[side] = lab
        return out

    @staticmethod
    def _centres(lab):
        cs = []
        n = len(lab)
        i = 0
        while i < n:
            if lab[i] != 1:
                i += 1
                continue
            j = i
            while j + 1 < n and lab[j + 1] == 1:
                j += 1
            lo, hi = D_MIN + i * BIN, D_MIN + (j + 1) * BIN
            lo_real = i > 0 and lab[i - 1] == 0
            hi_real = j + 1 < n and lab[j + 1] == 0
            length = hi - lo
            if lo_real and hi_real and 0.034 < length < 0.056:
                cs.append(0.5 * (lo + hi))
            elif hi_real and not lo_real and length > 0.008:
                cs.append(hi - PAGE_HALF)
            elif lo_real and not hi_real and length > 0.008:
                cs.append(lo + PAGE_HALF)
            i = j + 1
        return cs

    def _match(self, cs, s):
        """Detections that fit the card pattern at belt travel s: [(card index, implied s)]."""
        out = []
        for c in cs:
            b = c + s
            k = int(np.argmin([abs(b - bk) for bk in self.tiles]))
            if abs(self.tiles[k] - b) < 0.015:
                out.append((k, self.tiles[k] - c))
        return out

    def _reacquire(self, cs, s_pred):
        """Belt travel that aligns the most detections with the known cards, near the prediction."""
        best, best_n = None, 0
        for c in cs:
            for bk in self.tiles:
                cand = bk - c
                if abs(cand - s_pred) > 0.05:
                    continue
                n = sum(1 for c2 in cs if min(abs(c2 + cand - b2) for b2 in self.tiles) < 0.006)
                if n > best_n or (n == best_n and best is not None and abs(cand - s_pred) < abs(best - s_pred)):
                    best, best_n = cand, n
        return best if best_n >= max(1, (len(cs) + 1) // 2) else None

    def _track(self, obs):
        labs = self._labels(obs)
        cs = sorted(self._centres(labs["left"]) + self._centres(labs["right"]))
        s_pred = self.s + self.v
        meas = self._match(cs, s_pred)
        s_new = float(np.median([m for _, m in meas])) if meas else None
        gated = s_new is not None and abs(s_new - s_pred) >= 0.012
        if gated:
            s_new = None
        # detections close to a known card but not on it mean the prediction has drifted
        drift = gated or (s_new is None and any(
            0.015 <= min(abs(c + s_pred - b) for b in self.tiles) < NEW_GAP for c in cs))
        if drift and self.miss >= 2:                  # lost: search for the pattern offset
            s_re = self._reacquire(cs, s_pred)
            if s_re is not None:
                meas = self._match(cs, s_re)
                s_new = float(np.median([m for _, m in meas])) if meas else None
        if s_new is not None:
            self.s = max(s_new, self.s - 0.004)          # the belts never run backwards
            self.miss = 0
            self.hist = (self.hist + [(self.t, self.s)])[-V_WINDOW:]
            if len(self.hist) >= 3 and self.hist[-1][0] > self.hist[0][0]:
                ts = np.array([h[0] for h in self.hist], float)
                ss = np.array([h[1] for h in self.hist], float)
                self.v = float(np.clip(np.polyfit(ts, ss, 1)[0], 0.0, 0.01))
            for k, m in meas:          # refine card positions in belt coordinates
                self.tiles[k] += 0.3 * (self.s - m)
        else:
            self.s = s_pred
            self.miss += 1 if drift else 0
        if self.miss == 0:             # cards not seen before
            for c in cs:
                b = c + self.s
                if c > 0.04 and all(abs(b - bk) >= NEW_GAP for bk in self.tiles):
                    self.tiles.append(b)
            self.tiles.sort()
        log(f"t={self.t} s={self.s:.4f} v={self.v:.4f} miss={self.miss} cs={[round(c, 3) for c in cs]} "
            f"d={[round(b - self.s, 3) for b in self.tiles]}")

    # ---------------------------------------------------------------- control
    def act(self, obs):
        self.t = obs["step"]
        self._track(obs)
        press = False
        if self.press_t is not None and self.t - self.press_t < 1:
            press = True
        elif self.press_t is None or self.t - self.press_t >= 3:
            self.press_t = None
            pending = [b for b in self.tiles[self.next_idx:]] if self.next_idx < len(self.tiles) else []
            # cards already well past the heads are no longer pending
            while self.next_idx < len(self.tiles) and self.tiles[self.next_idx] - self.s < -0.02:
                self.next_idx += 1
            if self.next_idx < len(self.tiles):
                d = self.tiles[self.next_idx] - self.s
                if d - self.v * LATENCY <= FIRE_D:
                    self.press_t = self.t
                    self.next_idx += 1
                    press = True
                    log(f"t={self.t} PRESS d={d:.4f}")
        z = PRESS_Z if press else HOVER_Z
        act = []
        for side in ("left", "right"):
            x, y = KEY_XY[side]
            act += [x, y, z] + Q_DOWN + [1.0]
        return {"type": "ee", "action": act}
