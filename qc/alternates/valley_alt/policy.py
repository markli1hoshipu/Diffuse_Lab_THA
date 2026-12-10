"""Alternative controller for stop_valley_ball (QC: a second, independently built solution).

Differs from the reference in how each piece is done: colours are segmented in HSV; the ramp's
exit lip is found from the ramp's own points rather than from the red line; the arm is chosen
from the red line's side; the ball is located by a least-squares sphere fit and tracked with an
alpha-beta filter in (x, y); the bat's disc is located by fitting a circle of its known radius to
its upper rim; the bat is held further out along the flight path; a black ball close to the red
one moves the bat by a fixed amount instead of a computed one; the end-effector moves in steps of
a different size and grasps at a different height.
"""
import numpy as np
import cv2

TABLE_Z = 0.74
Q_DOWN = [0.5, -0.5, 0.5, 0.5]
TIP = 0.12
DISC_R = 0.055
STEP = 0.05
BALL_R = 0.018
HOLD_OUT = 0.075          # bat plane this far past the exit lip
DODGE = 0.035             # bat shift away from a close black ball
DODGE_IF = 0.12           # ... when the balls leave the ramp closer than this


def comps(mask, min_px=4):
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    return [lab == i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= min_px]


def fit_sphere(pts, r=BALL_R):
    """Least-squares sphere centre with a known radius (Gauss-Newton from the centroid)."""
    c = pts.mean(0) + np.array([0.0, 0.0, -0.5 * r])
    for _ in range(8):
        d = pts - c
        n = np.linalg.norm(d, axis=1)
        n[n < 1e-6] = 1e-6
        res = n - r
        J = -d / n[:, None]
        step, *_ = np.linalg.lstsq(J, -res, rcond=None)
        c = c + step
        if np.linalg.norm(step) < 1e-5:
            break
    return c


class AB:
    """Alpha-beta filter on a ball's (x, y) per action."""
    def __init__(self, p):
        self.p = np.asarray(p[:2], float)
        self.v = np.zeros(2)
        self.z = float(p[2])
        self.n = 1
        self.miss = 0

    def update(self, p, a=0.6, b=0.25):
        pred = self.p + self.v
        r = np.asarray(p[:2]) - pred
        self.p = pred + a * r
        self.v = self.v + b * r
        self.z = 0.6 * self.z + 0.4 * float(p[2])
        self.n += 1
        self.miss = 0

    def coast(self):
        if self.miss < 3:                # extrapolate briefly, then hold the last estimate
            self.p = self.p + self.v
        self.miss += 1

    def y_at(self, x):
        if abs(self.v[0]) < 1e-4 or self.n < 4:
            return float(self.p[1])
        return float(self.p[1] + self.v[1] / self.v[0] * (x - self.p[0]))


class Policy:
    def reset(self, info):
        self.rays = None
        self.state = "look"
        self.t = 0
        self.red = None
        self.blk = None
        self.cmd = None
        self.home = None
        self.peeked = False

    def _pts(self, cam):
        dep = cam["depth"]
        K, E = cam["intrinsic_cv"], cam["extrinsic_cv"]
        if self.rays is None:
            h, w = dep.shape
            u, v = np.meshgrid(np.arange(w), np.arange(h))
            self.rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones((h, w))], -1)
        P = (self.rays * dep[..., None] - E[:, 3]) @ E[:, :3]
        P[dep <= 0] = np.nan
        return P

    @staticmethod
    def _hsv(rgb):
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        red = ((h < 8) | (h > 170)) & (s > 120) & (v > 110)
        black = v < 90
        wood = (h >= 10) & (h <= 22) & (s > 75) & (v > 90)
        return red, black, wood

    def _look(self, P, red, wood):
        z = P[..., 2]
        line = red & (z < TABLE_Z + 0.008)
        lp = P[line]
        lp = lp[np.isfinite(lp).all(1)]
        if len(lp) < 5:
            return False
        self.line_x = float(np.median(lp[:, 0]))
        self.s = 1.0 if self.line_x > 0 else -1.0
        self.arm = "right" if self.s > 0 else "left"
        # exit lip: ramp points between the valley and the red line; the lip is their outermost x
        rm = (z > TABLE_Z + 0.06) & (z < TABLE_Z + 0.18) & (P[..., 1] > -0.12) & (P[..., 1] < 0.30) \
            & (self.s * P[..., 0] > 0.0) & (self.s * P[..., 0] < self.s * self.line_x - 0.01) & ~red
        rp = P[rm]
        rp = rp[np.isfinite(rp).all(1)]
        if len(rp) < 30:
            return False
        xs = self.s * rp[:, 0]
        self.lip_x = self.s * float(np.percentile(xs, 99.5))
        near = rp[xs > np.percentile(xs, 99.5) - 0.03]
        self.lip_z = float(np.percentile(near[:, 2], 40))
        self.y_lo, self.y_hi = (float(v) for v in np.percentile(rp[:, 1], [1, 99]))
        wm = wood & (P[..., 1] < -0.15) & (z > TABLE_Z + 0.03) & (z < TABLE_Z + 0.10) & (self.s * P[..., 0] > 0.1)
        wp = P[wm]
        wp = wp[np.isfinite(wp).all(1)]
        if len(wp) < 5:
            return False
        self.handle = np.median(wp, 0)
        return True

    def _bat(self, P, red, ee):
        """Disc centre: a circle of the disc's known radius fitted to its upper rim."""
        z = P[..., 2]
        m = red & (np.abs(P[..., 0] - ee[0]) < 0.06) & (P[..., 1] > ee[1]) & (P[..., 1] < ee[1] + 0.25)             & (z < ee[2] - 0.02) & (z > TABLE_Z + 0.02)
        pts = P[m]
        pts = pts[np.isfinite(pts).all(1)]
        if len(pts) < 25:
            return None
        yb = np.round(pts[:, 1] / 0.004)
        rim = np.array([[y * 0.004, pts[yb == y, 2].max()] for y in np.unique(yb) if (yb == y).sum() >= 2])
        if len(rim) < 8 or np.ptp(rim[:, 0]) < 0.05:
            return None
        c = np.array([rim[:, 0].mean(), rim[:, 1].max() - DISC_R])
        for _ in range(10):
            d = rim - c
            n = np.linalg.norm(d, axis=1)
            J = -d / n[:, None]
            step, *_ = np.linalg.lstsq(J, -(n - DISC_R), rcond=None)
            c = c + step
            if np.linalg.norm(step) < 1e-5:
                break
        res = np.abs(np.linalg.norm(rim - c, axis=1) - DISC_R)
        if np.median(res) > 0.004:
            return None
        return np.array([np.median(pts[:, 0]), c[0], c[1]])

    def _balls(self, P, red, black):
        z = P[..., 2]
        reg = (z > TABLE_Z + 0.025) & (z < TABLE_Z + 0.30) & (P[..., 1] > self.y_lo - 0.02) \
            & (P[..., 1] < self.y_hi + 0.02) & (self.s * P[..., 0] < self.s * self.lip_x + 0.01)
        out = []
        for mask in (red & reg, black & reg & (z < TABLE_Z + 0.17)):
            found = []
            for m in comps(mask):
                pts = P[m]
                pts = pts[np.isfinite(pts).all(1)]
                if len(pts) >= 5 and np.ptp(pts, 0).max() < 0.045:
                    found.append(fit_sphere(pts))
            out.append(found)
        return out

    def _track(self, f, found):
        if not found:
            if f is not None:
                f.coast()
            return f
        if f is None:
            return AB(found[0])
        pred = f.p + f.v
        best = min(found, key=lambda c: np.linalg.norm(c[:2] - pred))
        if np.linalg.norm(best[:2] - pred) < 0.08:
            f.update(best)
        elif f.miss >= 3:                # lost it (hidden, or bounced): start a new track
            return AB(min(found, key=lambda c: np.linalg.norm(c[:2] - f.p)))
        else:
            f.coast()
        return f

    def _move(self, tgt):
        d = np.asarray(tgt) - self.cmd
        n = float(np.linalg.norm(d))
        self.cmd = self.cmd + (d * (STEP / n) if n > STEP else d)
        return n

    def act(self, obs):
        cam = obs["cameras"]["head_camera"]
        P = self._pts(cam)
        red, black, wood = self._hsv(cam["rgb"])
        ee = {k: np.asarray(obs["endpose"][k][:3], float) for k in ("left", "right")}
        if self.home is None:
            self.home = {k: v.copy() for k, v in ee.items()}
        g = 1.0
        if self.state == "look":
            if not self._look(P, red, wood):
                return self._out(1.0)
            self.cmd = ee[self.arm].copy()
            self.state = "over"
        else:
            rb, bb = self._balls(P, red, black)
            self.red = self._track(self.red, rb)
            self.blk = self._track(self.blk, bb)
        if self.state == "over":
            if self._move(self.handle + [0, 0, TIP + 0.025]) < 0.006:
                self.state, self.k = "shut", 0
        elif self.state == "shut":
            g = 0.0
            self.k += 1
            if self.k >= 3:
                self.state = "lift"
                self.up = self.cmd + [0, 0, 0.08]
                self.cal = []
                self.waited = 0
        elif self.state == "lift":
            g = 0.0
            if self._move(self.up) < 0.008:
                self.waited += 1
                b = self._bat(P, red, ee[self.arm])
                if b is not None:
                    self.cal.append(b - ee[self.arm])
                if len(self.cal) >= 3 or (self.cal and self.waited >= 6):
                    self.off = np.mean(self.cal, 0)
                    self.state = "guard"
                elif self.waited >= 6 and not self.peeked:
                    # the arm may hide the disc: carry the bat forward, out from under the arm
                    self.up = self.up + [0, 0.15, 0]
                    self.waited, self.peeked = 0, True
                elif self.waited >= 6:          # the bat did not come up: grasp again
                    self.state = "over"
                    self.peeked = False
        elif self.state == "guard":
            g = 0.0
            self._move(self._target() - self.off)
        self.t += 1
        return self._out(g)

    def _target(self):
        x = self.lip_x + self.s * HOLD_OUT
        y = 0.5 * (self.y_lo + self.y_hi)
        z = self.lip_z + BALL_R + 0.01
        if self.red is not None:
            y = self.red.y_at(self.lip_x)
            y = float(np.clip(y, self.y_lo + 0.02, self.y_hi - 0.02))
            if self.red.miss == 0 and self.s * self.red.p[0] > self.s * self.lip_x - 0.05:
                z = 0.5 * (z + self.red.z + 0.005)
                z = float(np.clip(z, self.lip_z + BALL_R - 0.01, self.lip_z + BALL_R + 0.04))
            if self.blk is not None and self.blk.n >= 3:
                yb = self.blk.y_at(self.lip_x)
                above = self.red.p[1] > self.blk.p[1]
                if (y > yb) != above:           # the balls cannot cross: trust where it is now
                    y = float(self.red.p[1])
                if abs(y - yb) < DODGE_IF:
                    y += DODGE if above else -DODGE
        return np.array([x, y, z])

    def _out(self, g):
        a = []
        for k in ("left", "right"):
            if self.cmd is not None and k == self.arm:
                a += list(self.cmd) + Q_DOWN + [g]
            else:
                a += list(self.home[k]) + Q_DOWN + [1.0]
        return {"type": "ee", "action": [float(v) for v in a]}
