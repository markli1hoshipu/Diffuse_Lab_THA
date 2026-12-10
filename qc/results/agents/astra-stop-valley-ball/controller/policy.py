"""RGB-D controller for the valley-ball station. All positions are in metres."""

from collections import deque

import numpy as np


DOWN = [0.5, -0.5, 0.5, 0.5]
TABLE_Z = 0.740
HANDLE_TOP_Z = TABLE_Z + 0.075
DISC_REST_Z = TABLE_Z + 0.077
APPROACH, LOWER, CLOSE, LIFT, BLOCK = range(5)


class Policy:
    def reset(self, info: dict) -> None:
        self.side = None
        self.phase = APPROACH
        self.ticks = 0
        self.ball_y = deque(maxlen=20)

    def _world_points(self, cam):
        depth = cam["depth"]
        if self.side is None:
            v, u = np.indices(depth.shape, dtype=np.float32)
            k = cam["intrinsic_cv"]
            rays = np.stack(((u + 0.5 - k[0, 2]) / k[0, 0],
                             (v + 0.5 - k[1, 2]) / k[1, 1],
                             np.ones_like(depth)), axis=-1)
            extrinsic = cam["extrinsic_cv"]
            self.rays = rays @ extrinsic[:, :3]
            self.eye = -extrinsic[:, 3] @ extrinsic[:, :3]
        return self.rays * depth[:, :, None] + self.eye

    def _locate_station(self, points, red, wood, poses):
        x, y, z = points.transpose(2, 0, 1)
        line = red & (abs(z - (TABLE_Z + 0.002)) < 0.003) & (y > -0.11)
        handle = (wood & (abs(x) > 0.12) & (abs(x) < 0.45) &
                  (y < -0.17) & (abs(z - HANDLE_TOP_Z) < 0.004))

        if line.any():
            self.line_x = np.median(x[line])
            self.initial_y = np.median(y[line])
        else:
            # When the line is occluded, the stand is still outside the lip.
            stand = handle if handle.any() else red & (y < -0.12)
            stand_x = np.median(x[stand]) if stand.any() else 0.26
            self.line_x = stand_x - np.sign(stand_x) * 0.065
            self.initial_y = 0.07

        self.sign = 1 if self.line_x > 0 else -1
        self.side = "right" if self.sign == 1 else "left"
        other = "left" if self.sign == 1 else "right"
        self.rest = list(poses[other]) + [1.0]

        handle &= x * self.sign > 0
        if handle.any():
            hx, hy = np.median(points[handle], axis=0)[:2]
            # The shaft runs along y. Its outer end stays visible even when
            # the parked wrist hides part of the disc.
            self.disc_y = np.quantile(y[handle], 0.02) + 0.158
        else:
            disc = (red & (x * self.sign > 0) & (y < -0.09) &
                    (z > TABLE_Z + 0.01) & (z < DISC_REST_Z + 0.06))
            hx = np.median(x[disc]) if disc.any() else self.line_x + self.sign * 0.065
            self.disc_y = np.median(y[disc]) if disc.any() else -0.16
            hy = self.disc_y - 0.11
        self.grasp = np.array([hx, hy, HANDLE_TOP_Z + 0.111])

        # Sample the rolling surface just inside the exit, away from its
        # vertical edge, and allow for the rise to the lip and ball radius.
        lip = ((abs((x - self.line_x) * self.sign + 0.061) < 0.006) &
               (abs(y - self.initial_y) < 0.05) & (z > 0.77) & (z < 0.93))
        self.height = (np.median(z[lip]) if lip.any() else 0.85) + 0.035

    def act(self, obs: dict) -> dict:
        cam = obs["cameras"]["head_camera"]
        points = self._world_points(cam)
        x, y, z = points.transpose(2, 0, 1)
        r, g, b = cam["rgb"].astype(np.float32).transpose(2, 0, 1)
        red = (r > 1.45 * g) & (r > 1.4 * b) & (r > 60)
        if self.side is None:
            wood = (r > 1.37 * b) & (g > 1.16 * b) & (r < 1.42 * g)
            self._locate_station(points, red, wood, obs["endpose"])

        # Only track on the ramp. This excludes the line and the carried bat.
        ball = (red & (z > 0.755) & (z < 1.1) & (y > -0.12) &
                ((x - self.line_x) * self.sign < -0.085))
        if np.count_nonzero(ball) >= 12:
            self.ball_y.append(np.median(y[ball]) + 0.003)

        dest = self.grasp.copy()
        if self.phase == APPROACH:
            dest[2] += 0.10
        elif self.phase == LIFT:
            dest[2] += 0.14
        elif self.phase == BLOCK:
            catch_y = np.median(self.ball_y) if self.ball_y else self.initial_y
            dest += [self.line_x - self.grasp[0], catch_y - self.disc_y,
                     self.height - DISC_REST_Z]

        ee = np.asarray(obs["endpose"][self.side][:3])
        delta = dest - ee
        distance = np.linalg.norm(delta)
        target = ee + delta * min(1.0, 0.045 / max(distance, 1e-6))
        grip = float(self.phase < CLOSE)
        # Clearing the holder only requires height. The loaded arm can settle
        # a centimetre below its requested pose.
        tolerance = 0.025 if self.phase == LIFT else 0.011
        if self.phase < BLOCK and distance < tolerance:
            self.ticks += 1
            if self.ticks >= (4 if self.phase == CLOSE else 1):
                self.phase += 1
                self.ticks = 0

        active = target.tolist() + DOWN + [grip]
        action = active + self.rest if self.side == "left" else self.rest + active
        return {"type": "ee", "action": action}
