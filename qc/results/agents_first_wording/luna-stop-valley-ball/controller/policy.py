import cv2
import numpy as np


DOWN = [0.5, -0.5, 0.5, 0.5]


class Policy:
    def reset(self, info: dict) -> None:
        self.info = info
        self.prev_ball = None
        self.ball_direction = None
        self.direction_candidate = None
        self.direction_count = 0
        self.arm = None
        self.grasp = None
        self.phase = 0
        self.last_ball = None
        self.last_step = -1
        self.disc_offset = np.array([0.0, 0.10, -0.10])
        self.target_disc = None

    @staticmethod
    def _world_from_pixel(u, v, z, K, inv_ext):
        p = np.array([(u - K[0, 2]) * z / K[0, 0],
                      (v - K[1, 2]) * z / K[1, 1], z, 1.0])
        return (inv_ext @ p)[:3]

    def _vision(self, obs):
        cam = obs["cameras"]["head_camera"]
        rgb = cam["rgb"]
        depth = cam["depth"]
        K = cam["intrinsic_cv"]
        ext = np.vstack((cam["extrinsic_cv"], [0., 0., 0., 1.]))
        inv_ext = np.linalg.inv(ext)

        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        red = (cv2.inRange(hsv, np.array([0, 100, 65]), np.array([13, 255, 255])) |
               cv2.inRange(hsv, np.array([168, 100, 65]), np.array([180, 255, 255])))
        n, labels, stats, centers = cv2.connectedComponentsWithStats(red)
        candidates = []
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            if area < 15 or area > 220 or w < 4 or h < 4 or w > 20 or h > 20:
                continue
            # The ball rolls on the ramp in the upper part of the image; this
            # excludes the compact red face of the parked bat below the ramp.
            if y > 150:
                continue
            # The ball is compact. This excludes the vertical red marker and bat.
            if max(w, h) / max(1, min(w, h)) > 1.8:
                continue
            ys, xs = np.where(labels == i)
            zs = depth[ys, xs]
            valid = zs[(zs > 0.2) & np.isfinite(zs)]
            if len(valid) == 0:
                continue
            z = float(np.median(valid))
            u, v = centers[i]
            point = self._world_from_pixel(u, v, z, K, inv_ext)
            # Correct the visible surface of the ball back toward its centre.
            point += np.array([0.0, -0.007, 0.016])
            candidates.append((point, float(u), float(v), int(area)))

        ball = None
        if candidates:
            if self.prev_ball is None:
                # Initially the ball is near one of the ramp's high ends.
                ball = max(candidates, key=lambda q: (abs(q[1] - 160), q[3]))
            else:
                ball = min(candidates, key=lambda q: np.linalg.norm(q[0] - self.prev_ball))
            if self.prev_ball is not None:
                dx = ball[0][0] - self.prev_ball[0]
                if abs(dx) > 0.003:
                    sign = 1.0 if dx > 0 else -1.0
                    if sign == self.direction_candidate:
                        self.direction_count += 1
                    else:
                        self.direction_candidate = sign
                        self.direction_count = 1
                    # Ignore a one-frame jump between red objects before
                    # selecting which arm moves to the bat.
                    if self.ball_direction is None and self.direction_count >= 2:
                        self.ball_direction = sign
            self.prev_ball = ball[0].copy()
            self.last_ball = ball[0].copy()

        # Locate the wooden handle by its brown HSV colour. The ramp is excluded
        # by requiring a compact component in the foreground half of the image.
        brown = cv2.inRange(hsv, np.array([5, 40, 40]), np.array([30, 255, 220]))
        nb, lab_b, st_b, cen_b = cv2.connectedComponentsWithStats(brown)
        handles = []
        for i in range(1, nb):
            x, y, w, h, area = st_b[i]
            if y < 150 or area < 80 or area > 600 or not (4 <= w <= 18) or not (18 <= h <= 55):
                continue
            # A handle has a narrow vertical image footprint.
            if h / max(w, 1) < 1.6:
                continue
            ys, xs = np.where(lab_b == i)
            zs = depth[ys, xs]
            valid = zs[(zs > 0.2) & np.isfinite(zs)]
            if len(valid) == 0:
                continue
            z = float(np.median(valid))
            u, v = cen_b[i]
            p = self._world_from_pixel(u, v, z, K, inv_ext)
            handles.append((p, int(area)))

        return ball, handles

    @staticmethod
    def _pose_action(obs, arm, target, grip):
        action = []
        for side in ("left", "right"):
            p = np.asarray(obs["endpose"][side], dtype=float)
            if side == arm and target is not None:
                xyz = target
                quat = DOWN
                g = grip
            else:
                xyz, quat = p[:3], p[3:7]
                g = float(obs["endpose"].get(side + "_gripper", 1.0))
            action.extend([float(xyz[0]), float(xyz[1]), float(xyz[2])])
            action.extend([float(v) for v in quat])
            action.append(float(g))
        return {"type": "ee", "action": action}

    def act(self, obs: dict) -> dict:
        ball, handles = self._vision(obs)
        step = int(obs["step"])

        # Infer which end of the ramp is the exit from the ball's first motion.
        if self.arm is None and self.ball_direction is not None:
            self.arm = "right" if self.ball_direction > 0 else "left"

        if self.arm is None:
            # Give the ball a frame or two to reveal its direction.
            return self._pose_action(obs, "left", None, 1.0)

        if self.grasp is None and handles:
            sign = -1 if self.arm == "left" else 1
            # Handle candidates are typically only on the exit side; choose the
            # one closest to the corresponding robot in world x.
            handle = min(handles, key=lambda h: abs(h[0][0] - sign * 0.25))[0]
            # Grip the lower half of the visible shaft, away from the disc.
            self.grasp = handle.copy()
            self.grasp[1] -= 0.03

        if self.phase == 0 and self.grasp is not None:
            # Move above the handle with the gripper open.
            target = self.grasp + np.array([0., 0., 0.12 + 0.025])
            self.phase = 1
            return self._pose_action(obs, self.arm, target, 1.0)

        if self.phase == 1 and self.grasp is not None:
            # Close around the wooden handle.
            target = self.grasp + np.array([0., 0., 0.12])
            self.phase = 2
            return self._pose_action(obs, self.arm, target, 0.0)

        if self.phase == 2:
            # Lift clear of the holder before translating the bat.
            target = self.grasp + np.array([0., 0., 0.17])
            self.phase = 3
            return self._pose_action(obs, self.arm, target, 0.0)

        if self.phase == 3:
            # The ball leaves the ramp travelling along x while remaining in
            # its y lane. Move the bat from its holder (in front of the arm)
            # back across the table into that lane, and lift its centre just
            # above the ball's height at the lip.
            self.target_disc = self.grasp + np.array([0., 0.30, 0.18])
            self.phase = 4

        if self.target_disc is not None:
            # The bat stand is offset in front of the ramp, and each run puts
            # the ball in a different lane. Keep the disc face centred on the
            # ball's measured world y lane while it is still on the ramp.
            if self.last_ball is not None:
                self.target_disc[1] = self.last_ball[1] - self.disc_offset[1]
                if self.ball_direction is not None and self.ball_direction * self.last_ball[0] > 0.10:
                    # Match the ball's observed height near the exit lip.
                    self.target_disc[2] = self.last_ball[2] + 0.10
            return self._pose_action(obs, self.arm, self.target_disc, 0.0)

        return self._pose_action(obs, self.arm, None, 1.0)
