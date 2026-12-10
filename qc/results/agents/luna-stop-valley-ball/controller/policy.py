import numpy as np
import cv2


DOWN = np.array([0.5, -0.5, 0.5, 0.5], dtype=float)
BALL_R = 0.018


class Policy:
    def reset(self, info):
        self.info = info
        self.hist = []
        self.exit_sign = None
        self.arm = None
        self.stage = "choose"
        self.grasp = None
        self.offset = None
        self.target = None
        self.pick_wait = 0
        self.previous_ball_uv = None
        self.line_x = None

    def _world(self, u, v, d, K, E):
        if d <= 0:
            return None
        cam = np.array([(u-K[0, 2])*d/K[0, 0], (v-K[1, 2])*d/K[1, 1], d, 1.0])
        inv = np.linalg.inv(np.vstack((E, [0., 0., 0., 1.])))
        p = (inv @ cam)[:3]
        # The depth camera sees the front surface of the ball.
        p += inv[:3, 2] * BALL_R
        return p

    def _detections(self, obs):
        c = obs["cameras"]["head_camera"]
        rgb = c["rgb"]
        depth = c["depth"]
        K, E = c["intrinsic_cv"], c["extrinsic_cv"]
        r, g, b = [rgb[:, :, i].astype(np.int16) for i in range(3)]
        mask = (r > 100) & (r > g * 1.35) & (r > b * 1.30) & ((r-g) > 35)
        n, lab, stats, cent = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
        cand = []
        lines = []
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            if 20 <= h <= 100 and 2 <= w <= 10 and area >= 35:
                u0, v0 = cent[i]
                pix0 = (lab == i) & (depth > .2)
                if np.any(pix0):
                    d0 = float(np.median(depth[pix0]))
                    lpt = self._world(float(u0), float(v0), d0, K, E)
                    lines.append((float(lpt[0]), float(u0)))
            if area < 18 or area > 180 or h > 18 or w > 18:
                continue
            aspect = max(w, h) / max(1, min(w, h))
            if aspect > 2.25:
                continue
            u, v = cent[i]
            # The bat edge and its holder occupy the lower part of the image.
            # Ball centers remain above this band, including during the flight.
            if v > 160:
                continue
            pix = (lab == i) & (depth > .2)
            if not np.any(pix):
                continue
            d = float(np.median(depth[pix]))
            p = self._world(float(u), float(v), d, K, E)
            if p is None:
                continue
            # Prefer a compact, ball-sized component, and temporal continuity.
            score = abs(area - 75) / 75 + .6 * abs(aspect - 1)
            if self.previous_ball_uv is not None:
                score += min(3., np.linalg.norm(np.array([u, v])-self.previous_ball_uv)/45.)
            cand.append((score, np.array([u, v]), p, area))
        if not cand:
            if self.exit_sign is not None and lines:
                # The painted line lies between the ramp exit and the bat holder.
                arm_x = obs["endpose"]["left" if self.exit_sign < 0 else "right"][0]
                valid = [lx for lx, _ in lines if (lx > arm_x if self.exit_sign < 0 else lx < arm_x)]
                if valid:
                    self.line_x = min(valid, key=lambda x: abs(x-arm_x))
            return None
        _, uv, p, _ = min(cand, key=lambda z: z[0])
        self.previous_ball_uv = uv
        if self.exit_sign is not None and lines:
            arm_x = obs["endpose"]["left" if self.exit_sign < 0 else "right"][0]
            valid = [lx for lx, _ in lines if (lx > arm_x if self.exit_sign < 0 else lx < arm_x)]
            if valid:
                self.line_x = min(valid, key=lambda x: abs(x-arm_x))
        return p, uv

    def _handle(self, obs, sign):
        c = obs["cameras"]["head_camera"]
        rgb, depth = c["rgb"], c["depth"]
        r, g, b = [rgb[:, :, i].astype(np.int16) for i in range(3)]
        # The wooden handle is the small brown component below the arm wrist.
        mask = (r > g + 18) & (g > b + 15) & (r > 100) & (g < 215) & (b < 180)
        h, w = mask.shape
        xx = np.arange(w)[None, :]
        mask &= (xx < 145) if sign < 0 else (xx > 175)
        mask[:155] = False
        mask[226:] = False
        n, lab, stats, cent = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
        options = []
        for i in range(1, n):
            x, y, ww, hh, area = stats[i]
            if area < 35 or area > 500 or hh < 10 or hh > 60:
                continue
            u, v = cent[i]
            pix = (lab == i) & (depth > .2)
            if not np.any(pix):
                continue
            d = float(np.median(depth[pix]))
            options.append((area, u, v, d))
        if options:
            area, u, v, d = max(options)
            p = self._world(u, v, d, c["intrinsic_cv"], c["extrinsic_cv"])
            # Median-depth centroid can land on a noisy edge; the handle is narrow.
            return p
        # Geometric fallback for heavily occluded handles.
        poses = obs["endpose"]
        arm = "left" if sign < 0 else "right"
        ee = poses[arm][:3]
        return np.array([ee[0] + sign*.053, -.25, .81])

    def _action(self, obs, arm_target=None, grip=None):
        action = []
        for name in ("left", "right"):
            p = np.asarray(obs["endpose"][name], dtype=float)
            pos = p[:3].copy()
            quat = p[3:7].copy()
            g = float(obs["qpos"][name+"_gripper"])
            if self.arm == name and arm_target is not None:
                pos = np.asarray(arm_target, dtype=float)
                quat = DOWN
                g = float(grip)
            action.extend(pos.tolist() + quat.tolist() + [g])
        return {"type": "ee", "action": action}

    def act(self, obs):
        step = int(obs["step"])
        q = obs["qpos"]
        end = obs["endpose"]
        detected = self._detections(obs)
        if detected is not None:
            p, uv = detected
            self.hist.append((step, p))
            self.hist = self.hist[-8:]

        if self.stage == "choose":
            # The ball starts at the high end; the bat is placed at the opposite end.
            if detected is None:
                return self._action(obs)
            x = detected[0][0]
            self.exit_sign = -1 if x > .08 else 1
            self.arm = "left" if self.exit_sign < 0 else "right"
            h = self._handle(obs, self.exit_sign)
            self.grasp = h.copy()
            self.target = np.array([h[0], h[1], h[2]+.12])
            self.stage = "approach"

        if self.stage == "approach":
            goal = self.grasp + np.array([0., 0., .32])
            cur = end[self.arm][:3]
            if np.linalg.norm(cur-goal) < .035:
                self.stage = "lower"
            return self._action(obs, goal, 1.)

        if self.stage == "lower":
            goal = self.grasp + np.array([0., 0., .12])
            cur = end[self.arm][:3]
            if np.linalg.norm(cur-goal) < .025:
                self.stage = "close"
            return self._action(obs, goal, 1.)

        if self.stage == "close":
            self.pick_wait += 1
            goal = self.grasp + np.array([0., 0., .12])
            if self.pick_wait > 2:
                # From the visible red edge of the bat, its centre sits about 11 cm
                # farther from the robot than the grasp point.
                self.offset = np.array([0., .105, -.015])
                self.stage = "lift"
                bx = (self.line_x + self.exit_sign*.018) if self.line_x is not None else (self.grasp[0] - self.exit_sign*.055)
                self.target = np.array([bx, .11, .87])
            return self._action(obs, goal, 0.)

        if self.stage == "lift":
            # Raise the bat before translating it across the table. This keeps the
            # disc and handle clear of the holder and gives IK a reachable waypoint.
            goal = self.grasp + np.array([0., 0., .24])
            if np.linalg.norm(end[self.arm][:3]-goal) < .035:
                self.stage = "ready"
            return self._action(obs, goal, 0.)

        if self.stage == "ready":
            # Follow the ball's measured path along the ramp while there is still
            # time to get the disc to the exit. Different layouts have different
            # y offsets, so a fixed staging point misses some of them.
            if self.hist:
                # The ramp's lateral lane is visible from the first frame and is
                # mostly constant until the ball leaves the lip.
                self.target[1] = float(self.hist[-1][1][1])
            if len(self.hist) >= 3:
                hs = self.hist[-4:]
                ts = np.array([a[0] for a in hs], float) * .06
                ps = np.array([a[1] for a in hs])
                tt = ts-ts.mean()
                vel = (tt[:, None]*(ps-ps.mean(axis=0))).sum(axis=0) / max(1e-8, (tt*tt).sum())
                now = hs[-1][1]
                bx = (self.line_x+self.exit_sign*.018) if self.line_x is not None else (self.grasp[0]-self.exit_sign*.055)
                tau = (bx-now[0])/vel[0] if abs(vel[0]) > .05 else 0.
                if 0. <= tau < 1.8:
                    if self.line_x is not None:
                        tline = (self.line_x-now[0])/vel[0] if abs(vel[0]) > .05 else 0.
                        tair = max(0., tau-max(0., tline))
                    else:
                        tair = max(0., tau-.08)
                    pred = now + vel*tau
                    pred[2] -= 4.9*tair*tair
                    self.target = np.array([bx, pred[1], np.clip(pred[2], .84, 1.08)])
            disc = self.target
            goal = disc - self.offset + np.array([0., 0., .12])
            if np.linalg.norm(end[self.arm][:3]-goal) < .035:
                self.stage = "track"
            return self._action(obs, goal, 0.)

        # Predict the ball where it will cross the bat's vertical face (normal to x).
        if len(self.hist) >= 3:
            hs = self.hist[-4:]
            ts = np.array([a[0] for a in hs], float) * .06
            ps = np.array([a[1] for a in hs])
            tt = ts - ts.mean()
            vel = (tt[:, None] * (ps-ps.mean(axis=0))).sum(axis=0) / max(1e-8, (tt*tt).sum())
            now = hs[-1][1]
            # Stage the face just beyond the painted exit line so contact happens
            # before the ball has dropped to table height.
            bat_x = (self.line_x + self.exit_sign*.018) if self.line_x is not None else (self.grasp[0] - self.exit_sign*.055)
            vx = vel[0]
            tau = (bat_x-now[0])/vx if abs(vx) > .05 else 2.
            # Begin translating only when the crossing is close enough to be useful.
            if -.08 < tau < .85:
                tau = max(0., tau)
                pred = now + vel*tau
                tline = (self.line_x-now[0])/vx if self.line_x is not None else 0.
                tair = max(0., tau-max(0., tline))
                pred[2] -= 4.9*tair*tair
                self.target = np.array([bat_x, pred[1], max(.84, pred[2])])
        if self.target is None:
            self.target = np.array([self.grasp[0], .11, .87])
        if self.stage == "track":
            self.target[0] = (self.line_x + self.exit_sign*.018) if self.line_x is not None else (self.grasp[0] - self.exit_sign*.055)
            if self.hist:
                self.target[1] = float(self.hist[-1][1][1])
        goal = self.target - self.offset + np.array([0., 0., .12])
        return self._action(obs, goal, 0.)
