"""Alternative valid controller for punch_dual_holes, to check that the verifier does not depend
on details of the reference.

Differences from the reference controller:
- Perception: each pixel's camera ray is intersected with the card-top plane, and depth is only
  compared with that plane to tell cards, belt and occluders apart (the reference back-projects
  depth to 3-D points and thresholds their height).
- Tracking: each belt keeps its own list of card positions, and each key is pressed on its own
  schedule. The belt travel is shared by the two belts (they run in sync) and is filtered with an
  alpha-beta filter on the pooled measurements (the reference fits a line to recent estimates).
- Stops: in the stop-and-go modes a belt only stops with a card right under its head, so when
  the measured travel stops changing the filter's speed is zeroed and the next card within
  1.5 cm is pressed at once (the reference relies on its line fit reaching zero speed).
- Hover and press heights differ.
"""
import numpy as np

Q = [0.5, -0.5, 0.5, 0.5]
KEYS = {"left": (-0.26, 0.08), "right": (0.26, 0.08)}
HOVER_Z, PRESS_Z = 0.97, 0.905
CARD_TOP, BELT_Y, PUNCH_X, HALF = 0.764, -0.05, 0.20, 0.022
BIN, D_LO, D_HI = 0.002, -0.20, 0.45
LEAD = 0.8                      # actions from press command to the key firing
FIRST_CARD = 0.035              # card 0 starts this far from its head, hidden under it
ALPHA, BETA, V_MAX = 0.5, 0.15, 0.006
GATE = 0.012
NEW_GAP = 0.06                  # farther than this from every known card: a new card
STOP_SPAN, STOP_TOL = 4, 0.002  # travel measured on 4 of the last 5 actions, spread < 2 mm: stopped
STOP_NEAR = 0.015
DEBUG = False


class Policy:
    def reset(self, info):
        self.geo = None
        self.s, self.v, self.lost = 0.0, 0.0, 0
        self.cards = {"left": [FIRST_CARD], "right": [FIRST_CARD]}
        self.next = {"left": 0, "right": 0}
        self.press_t = {"left": None, "right": None}
        self.zhist, self.stopped = [], False

    # ------------------------------------------------------------ perception
    def _geometry(self, cam):
        K, E = cam["intrinsic_cv"], cam["extrinsic_cv"]
        R, t = E[:, :3], E[:, 3]
        centre = -R.T @ t
        h, w = cam["depth"].shape
        u, v = np.meshgrid(np.arange(w), np.arange(h))
        d_cam = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones((h, w))], -1)
        d_world = d_cam @ R                      # R^T applied to each ray
        s = (CARD_TOP - centre[2]) / d_world[..., 2]
        X = centre + d_world * s[..., None]      # where each ray meets the card-top plane
        self.geo = {"X": X[..., 0], "s": s, "band": np.abs(X[..., 1] - BELT_Y) < 0.015}

    def _profile(self, cam, sgn):
        g = self.geo
        gap = cam["depth"] - g["s"]              # >0: surface below the card-top plane
        bright = cam["rgb"].astype(np.float32).mean(-1)
        d = sgn * (g["X"] - sgn * PUNCH_X)
        sel = g["band"] & (sgn * g["X"] > 0.02)
        # fresh cards sit at the plane (gap ~ -0.001), punched ones ~7 mm higher (gap ~ -0.007),
        # the belt ~8 mm lower (gap ~ +0.008)
        card = sel & (gap > -0.012) & (gap < 0.004) & (bright > 95)
        belt = sel & ~card & (gap >= 0.004) & (gap < 0.03)
        n = int(round((D_HI - D_LO) / BIN))
        idx = np.clip(((d - D_LO) / BIN).astype(int), 0, n - 1)
        nc = np.bincount(idx[card], minlength=n)
        nb = np.bincount(idx[belt], minlength=n)
        lab = np.full(n, -1)
        lab[(nb >= 2) & (nb >= nc)] = 0
        lab[(nc >= 2) & (nc > nb)] = 1
        centres = []
        i = 0
        while i < n:
            if lab[i] != 1:
                i += 1
                continue
            j = i
            while j + 1 < n and lab[j + 1] == 1:
                j += 1
            lo, hi = D_LO + i * BIN, D_LO + (j + 1) * BIN
            lo_ok, hi_ok = i > 0 and lab[i - 1] == 0, j + 1 < n and lab[j + 1] == 0
            if lo_ok and hi_ok and 0.034 < hi - lo < 0.056:
                centres.append(0.5 * (lo + hi))
            elif hi_ok and hi - lo > 0.008:
                centres.append(hi - HALF)
            elif lo_ok and hi - lo > 0.008:
                centres.append(lo + HALF)
            i = j + 1
        return centres

    # -------------------------------------------------------------- tracking
    def _implied(self, side, cs, s):
        """Belt travel implied by each detection that matches a known card at travel s."""
        out = []
        for c in cs:
            k = int(np.argmin([abs(c + s - x) for x in self.cards[side]]))
            if abs(self.cards[side][k] - (c + s)) < 0.015:
                out.append(self.cards[side][k] - c)
        return out

    def _search(self, det, s_pred):
        """Travel within 5 cm of the prediction that puts the most detections on known cards."""
        best, best_n = None, 0
        for side, cs in det.items():
            for c in cs:
                for x in self.cards[side]:
                    cand = x - c
                    if abs(cand - s_pred) > 0.05:
                        continue
                    n = sum(min(abs(c2 + cand - x2) for x2 in self.cards[sd]) < 0.006
                            for sd, cs2 in det.items() for c2 in cs2)
                    if n > best_n:
                        best, best_n = cand, n
        total = sum(len(cs) for cs in det.values())
        return best if best_n >= max(1, (total + 1) // 2) else None

    def _update(self, det):
        s_pred = self.s + self.v
        imp = [m for side, cs in det.items() for m in self._implied(side, cs, s_pred)]
        z = float(np.median(imp)) if imp else None
        if z is not None:
            self.zhist = (self.zhist + [(self.t, z)])[-STOP_SPAN:]
        recent = [m for tt, m in self.zhist if self.t - tt < STOP_SPAN + 1]
        self.stopped = (self.s > 0.01 and len(recent) >= STOP_SPAN
                        and max(recent) - min(recent) < STOP_TOL)
        if self.stopped:
            self.v, s_pred = 0.0, self.s
        gated = z is not None and abs(z - s_pred) >= GATE
        if gated:
            z = None
        # detections near a known card but not on it: the prediction has drifted
        drift = gated or (z is None and any(0.015 <= min(abs(c + s_pred - x) for x in self.cards[side]) < NEW_GAP
                                            for side, cs in det.items() for c in cs))
        if drift and self.lost >= 2:
            z = self._search(det, s_pred)
            if z is not None:                     # re-locked: restart the filter there
                imp = [m for side, cs in det.items() for m in self._implied(side, cs, z)]
                z = float(np.median(imp)) if imp else z
                self.s, self.lost = max(z, self.s), 0
                return True
        if z is not None:
            r = z - s_pred
            self.s = s_pred + ALPHA * r
            self.v = float(np.clip(self.v + BETA * r, 0.0, V_MAX))
            self.lost = 0
            return True
        self.s = s_pred
        self.lost += 1 if drift else 0
        return self.lost == 0

    # ---------------------------------------------------------------- control
    def act(self, obs):
        cam = obs["cameras"]["head_camera"]
        t = self.t = obs["step"]
        if self.geo is None:
            self._geometry(cam)
        det = {"left": self._profile(cam, -1.0), "right": self._profile(cam, 1.0)}
        locked = self._update(det)
        if locked:                               # cards coming into view
            for side, cs in det.items():
                for c in cs:
                    x = c + self.s
                    if c > 0.04 and all(abs(x - y) >= NEW_GAP for y in self.cards[side]):
                        self.cards[side] = sorted(self.cards[side] + [x])
        out = []
        for side in ("left", "right"):
            press = self.press_t[side] == t
            if self.press_t[side] is None or t - self.press_t[side] >= 3:
                self.press_t[side] = None
                cards, k = self.cards[side], self.next[side]
                while k < len(cards) and cards[k] - self.s < -0.02:
                    k += 1
                due = k < len(cards) and (cards[k] - self.s - self.v * LEAD <= 0.004
                                          or (self.stopped and cards[k] - self.s < STOP_NEAR))
                if due:
                    self.press_t[side], press = t, True
                    k += 1
                self.next[side] = k
            if DEBUG:
                import sys
                print(f"t={t} {side} s={self.s:.4f} v={self.v:.4f} lost={self.lost} cs={[round(c, 3) for c in det[side]]} "
                      f"d={[round(x - self.s, 3) for x in self.cards[side]]} stop={int(self.stopped)} press={press}", file=sys.stderr, flush=True)
            x, y = KEYS[side]
            out += [x, y, PRESS_Z if press else HOVER_Z] + Q + [1.0]
        return {"type": "ee", "action": out}
