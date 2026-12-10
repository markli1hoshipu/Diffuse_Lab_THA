"""Reference controller for stop_valley_ball, from RGB-D and camera calibration only.

The head camera is back-projected to world points. At the first step the controller finds the
bat's wooden handle in its holder (the disc can be hidden under the arm's start pose), the red
line on the table past the ramp's exit, and the ramp's exit lane and height; the bat's side of the
table decides which arm to use. That arm closes its gripper just above the handle, which picks the
bat up, and lifts it; the disc's centre is then measured in the camera (its top edge, minus its
radius: the lower part of the disc is often shaded) to get the bat's offset from the end-effector.
If the arm hides the disc, the controller checks that the handle has left its holder (else it
grasps again) and uses the usual grasp offset until the disc comes into view. The arm then holds
the disc over the red line at the height the ball will have there, and moves it sideways to the
red ball's predicted crossing point, from a line fit of the ball's recent track on the ramp,
reflected off the rails. With a black ball in view, the red ball is kept on the side of the black
one it is on (they cannot pass each other) and the disc is shifted away from the black ball, so
that the red ball still hits the disc and the black one passes outside the hit radius.
"""
import sys

import numpy as np
import cv2

TABLE_Z = 0.74
Q_DOWN = [0.5, -0.5, 0.5, 0.5]           # wxyz, gripper pointing down
TIP = 0.12                               # fingertips below the end-effector point
STEP_MAX = 0.045                         # end-effector travel per action
BALL_R = 0.018
EXIT_BACK = 0.05                         # red line sits about this far past the ramp exit
DISC_R = 0.055                           # the bat's disc is 11 cm across
HIT_R = 0.059                            # disc radius plus a little: a ball this close counts
RISE = 0.015                             # the ball climbs about this much after leaving the ramp
# Disc centre relative to the end-effector after a grasp at handle + TIP + 0.03 (measured over many
# grasps); used until the disc has been seen, when the arm hides it right after the lift.
GRASP_OFFSET = np.array([-0.003, 0.107, -0.149])
DEBUG = False                            # True: print the survey and bat calibration to stderr


def log(*a):
    if DEBUG:
        print(*a, file=sys.stderr, flush=True)


def blobs(mask, min_px=4):
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    return [lab == i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= min_px]


class Policy:
    def reset(self, info):
        self.rays = None
        self.t = 0
        self.phase = "survey"
        self.side = None
        self.arm = None
        self.cmd = None
        self.hold = None
        self.offset = None
        self.head0 = None
        self.close_n = 0
        self.tries = 0
        self.measured = False
        self.red_track = []      # (t, x, y, z)
        self.blk_track = []
        self.exit_z = None
        self.line_x = None
        self.lane = None

    # ------------------------------------------------------------ perception
    def _world(self, cam):
        depth = cam["depth"]
        K, E = cam["intrinsic_cv"], cam["extrinsic_cv"]
        if self.rays is None:
            h, w = depth.shape
            u, v = np.meshgrid(np.arange(w), np.arange(h))
            self.rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones((h, w))], -1)
            self.campos = -E[:, :3].T @ E[:, 3]
        P = (self.rays * depth[..., None] - E[:, 3]) @ E[:, :3]
        P[depth <= 0] = np.nan
        return P

    @staticmethod
    def _masks(rgb):
        r, g, b = (rgb[..., i].astype(np.int16) for i in range(3))
        red = (r > 120) & (r - g > 60) & (r - b > 60)
        dark = rgb.max(-1) < 95
        brown = (r > 90) & (r - b > 45) & (r - g > 15) & (r - g < 70)
        return red, dark, brown

    def _find_head(self, P, red, ee):
        """Centre of the bat's disc held below and in front of the gripper, or None."""
        z = P[..., 2]
        m = red & (np.abs(P[..., 0] - ee[0]) < 0.05) & (P[..., 1] > ee[1] + 0.02) & (P[..., 1] < ee[1] + 0.22) \
            & (z > max(ee[2] - 0.30, TABLE_Z + 0.03)) & (z < ee[2] - 0.02)
        pts = P[m]
        pts = pts[np.isfinite(pts).all(1)]
        if len(pts) < 20:
            return None
        y0, y1 = np.percentile(pts[:, 1], [2, 98])
        z0, z1 = np.percentile(pts[:, 2], [2, 99])
        if not (0.07 < y1 - y0 < 0.13 and 0.06 < z1 - z0 < 0.13):
            return None
        # The disc's top edge is always in view; its lower part and sides can be shaded or hidden.
        top = pts[pts[:, 2] > z1 - 0.006]
        return np.array([float(np.median(pts[:, 0])), float(top[:, 1].mean()), z1 - DISC_R])

    def _handle_in_holder(self, P, brown):
        """True if the handle is still where the survey found it."""
        d = np.linalg.norm(P - self.handle, axis=-1)
        return int(np.count_nonzero(brown & (d < 0.03))) >= 6

    def _ball_near_bat(self):
        """True once the red ball is close enough to the exit to be confused with the disc."""
        return bool(self.red_track) and self.side * self.red_track[-1][1] > self.side * self.exit_x - 0.15

    def _sphere(self, P, m):
        pts = P[m]
        pts = pts[np.isfinite(pts).all(1)]
        if len(pts) < 4:
            return None
        ext = pts.max(0) - pts.min(0)
        if ext.max() > 0.05:
            return None
        c = pts.mean(0)
        d = c - self.campos
        return c + 0.75 * BALL_R * d / np.linalg.norm(d)

    def _survey(self, P, red, brown):
        z = P[..., 2]
        # handle: the wooden bar lying in its holder in front of the robot (the head can be
        # hidden under the arm's home pose, the handle is not)
        hm = brown & (P[..., 1] < -0.15) & (P[..., 1] > -0.42) & (z > TABLE_Z + 0.03) & (z < TABLE_Z + 0.10) \
            & (np.abs(P[..., 0]) > 0.12) & (np.abs(P[..., 0]) < 0.50)
        best = None
        for m in blobs(hm, 6):
            pts = P[m]
            pts = pts[np.isfinite(pts).all(1)]
            if len(pts) >= 6 and (best is None or len(pts) > len(best)):
                best = pts
        if best is None:
            return False
        self.handle = best.mean(0)
        self.side = 1.0 if self.handle[0] > 0 else -1.0
        self.arm = "right" if self.side > 0 else "left"
        # red line: flat red stripe on the table on the bat's side
        lm = red & (z < TABLE_Z + 0.008) & (self.side * P[..., 0] > 0.05)
        lp = P[lm]
        lp = lp[np.isfinite(lp).all(1)]
        self.line_x = float(np.median(lp[:, 0])) if len(lp) >= 5 else self.side * 0.21
        self.exit_x = self.line_x - self.side * EXIT_BACK
        # ramp: lane bounds from the rails' y extent; exit height from the ramp end
        rm = (z > TABLE_Z + 0.03) & (z < TABLE_Z + 0.20) & (P[..., 1] > -0.13) & (P[..., 1] < 0.32) \
            & (self.side * P[..., 0] > self.side * self.exit_x - 0.04) & (self.side * P[..., 0] < self.side * self.exit_x + 0.01) & ~red
        rp = P[rm]
        rp = rp[np.isfinite(rp).all(1)]
        if len(rp) > 30:
            ylo, yhi = np.percentile(rp[:, 1], [1, 99])
            self.lane = (float(ylo) + 0.006 + BALL_R, float(yhi) - 0.006 - BALL_R)
            top = rp[(rp[:, 1] > ylo + 0.02) & (rp[:, 1] < yhi - 0.02)]
            if len(top) > 10:
                self.exit_z = float(np.percentile(top[:, 2], 50)) + BALL_R
        log(f"survey handle={np.round(self.handle, 3)} "
            f"line_x={self.line_x:.3f} lane={self.lane} exit_z={self.exit_z}")
        return True

    def _balls(self, P, red, dark):
        z = P[..., 2]
        x_lim = self.side * P[..., 0] < self.side * self.line_x - 0.025
        onramp = (z > TABLE_Z + 0.02) & (z < TABLE_Z + 0.32) & (P[..., 1] > -0.12) & (P[..., 1] < 0.32) & x_lim
        rc = [c for c in (self._sphere(P, m) for m in blobs(red & onramp)) if c is not None]
        bc = [c for c in (self._sphere(P, m) for m in blobs(dark & onramp & (z < TABLE_Z + 0.17))) if c is not None]
        return rc, bc

    @staticmethod
    def _pick(cands, track):
        if not cands:
            return None
        if not track:
            return cands[0]
        last = np.array(track[-1][1:])
        return min(cands, key=lambda c: np.linalg.norm(c - last))

    def _predict(self, track):
        """Exit (y, z) of a ball from its recent track."""
        if not track:
            return None
        tr = np.array(track[-10:])
        x, y, z = tr[:, 1], tr[:, 2], tr[:, 3]
        xe = self.exit_x
        if len(tr) >= 3 and np.ptp(x) > 0.01:
            b, a = np.polyfit(x, y, 1)
            ye = a + b * xe
        else:
            ye = y[-1]
        if self.lane is not None:
            lo, hi = self.lane
            w = hi - lo
            if w > 0:
                ph = (ye - lo) % (2 * w)
                ye = lo + ph if ph <= w else hi - (ph - w)
        ze = self.exit_z if self.exit_z is not None else z[-1]
        if self.side * x[-1] > self.side * xe - 0.06:
            ze = 0.5 * (ze + z[-1]) if self.exit_z is not None else z[-1]
        return float(ye), float(ze)

    # ------------------------------------------------------------ control
    def _goto(self, tgt, step=STEP_MAX):
        d = np.asarray(tgt, float) - self.cmd
        n = float(np.linalg.norm(d))
        if n > step:
            d *= step / n
        self.cmd = self.cmd + d
        return n

    def act(self, obs):
        cam = obs["cameras"]["head_camera"]
        P = self._world(cam)
        red, dark, brown = self._masks(cam["rgb"])
        ep = {s: np.asarray(obs["endpose"][s], float) for s in ("left", "right")}
        if self.hold is None:
            self.hold = {s: ep[s][:3].copy() for s in ("left", "right")}
        grip = 1.0
        if self.phase == "survey":
            if self._survey(P, red, brown):
                self.cmd = ep[self.arm][:3].copy()
                self.phase = "approach"
            else:
                return self._action(1.0)
        if self.t > 0 or self.phase != "approach":
            rc, bc = self._balls(P, red, dark)
            r = self._pick(rc, self.red_track)
            if r is not None:
                self.red_track.append((self.t, *r))
            k = self._pick(bc, self.blk_track)
            if k is not None:
                self.blk_track.append((self.t, *k))

        if self.phase == "approach":
            if self._goto(self.handle + np.array([0, 0, TIP + 0.07])) < 0.01:
                self.phase = "descend"
        elif self.phase == "descend":
            if self._goto(self.handle + np.array([0, 0, TIP + 0.03])) < 0.004:
                self.phase = "close"
                self.close_n = 0
        elif self.phase == "close":
            grip = 0.0
            self.close_n += 1
            if self.close_n >= 2:
                self.phase = "lift"
                self.lift_to = self.cmd[2] + 0.10
        if self.phase in ("lift", "calib", "stage"):
            grip = 0.0
            ee = ep[self.arm][:3]
            if self.phase == "lift":
                if self._goto(np.array([self.cmd[0], self.cmd[1], self.lift_to])) < 0.01:
                    self.phase = "calib"
                    self.offs = []
                    self.calib_n = 0
            elif self.phase == "calib":
                self.calib_n += 1
                h = self._find_head(P, red, ee)
                if h is not None:
                    self.offs.append(h - ee)
                if len(self.offs) >= 2 or self.calib_n >= 6:
                    if self.offs:
                        self.offset = np.median(np.array(self.offs), 0)
                        self.measured = True
                        self.phase = "stage"
                        log(f"t={self.t} offset={np.round(self.offset, 3)} n={len(self.offs)}")
                    elif not self._handle_in_holder(P, brown):
                        # lifted but hidden under the arm: go on with the usual grasp offset
                        self.offset = GRASP_OFFSET.copy()
                        self.phase = "stage"
                        log(f"t={self.t} bat lifted but not seen; using the grasp offset")
                    else:
                        log(f"t={self.t} bat still in its holder; grasping again")
                        self.tries += 1
                        self.phase = "approach"
            else:
                if not self.measured and not self._ball_near_bat():
                    h = self._find_head(P, red, ee)
                    if h is not None:
                        self.offs.append(h - ee)
                        if len(self.offs) >= 2:
                            self.offset = np.median(np.array(self.offs[-2:]), 0)
                            self.measured = True
                            log(f"t={self.t} offset={np.round(self.offset, 3)} measured on the way")
                self._goto(self._head_target() - self.offset)
        self.t += 1
        return self._action(grip)

    def _head_target(self):
        lane_mid = 0.5 * (self.lane[0] + self.lane[1]) if self.lane else 0.08
        ze = self.exit_z if self.exit_z is not None else TABLE_Z + 0.125
        y = lane_mid
        pr = self._predict(self.red_track)
        if pr is not None:
            y, ze = pr
        pb = self._predict(self.blk_track) if self.blk_track and self.t - self.blk_track[-1][0] < 30 else None
        if pb is not None:
            # The balls share the lane and cannot pass each other: the red one leaves on the side
            # of the black one it is on now, at least a ball's width from it.
            if self.red_track and self.t - self.red_track[-1][0] < 5:
                side = np.sign(self.red_track[-1][2] - self.blk_track[-1][2]) or 1.0
            else:
                side = np.sign(y - pb[0]) or 1.0
            y = max(y, pb[0] + 2 * BALL_R) if side > 0 else min(y, pb[0] - 2 * BALL_R)
            # Disc centre between the two: the red ball inside the hit radius, the black outside.
            s = abs(y - pb[0])
            y = y + side * max(0.0, HIT_R - 0.5 * s)
        return np.array([self.line_x, y, ze + RISE])

    def _action(self, grip):
        a = {}
        for s in ("left", "right"):
            if s == self.arm and self.cmd is not None:
                a[s] = list(self.cmd) + Q_DOWN + [grip]
            else:
                a[s] = list(self.hold[s]) + Q_DOWN + [1.0]
        return {"type": "ee", "action": [float(v) for v in a["left"] + a["right"]]}
