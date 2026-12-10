"""Locate the bat and the exit in RGB-D, then hold the disc in the ball's lane."""
import numpy as np


class Policy:
    DOWN = (0.5, -0.5, 0.5, 0.5)
    TABLE_Z = 0.74

    def reset(self, info: dict) -> None:
        self.phase = "approach"
        self.rays = None
        self.ball_y = []
        self.close_steps = 0

    def _world_points(self, cam):
        if self.rays is None:
            k = cam["intrinsic_cv"]
            extrinsic = cam["extrinsic_cv"]
            v, u = np.indices(cam["depth"].shape)
            rays = np.stack(((u - k[0, 2]) / k[0, 0],
                             (v - k[1, 2]) / k[1, 1], np.ones_like(u)), axis=-1)
            self.rays = rays @ extrinsic[:, :3]
            self.origin = -extrinsic[:, 3] @ extrinsic[:, :3]

        return cam["depth"][:, :, None] * self.rays + self.origin

    def _locate_station(self, obs, points, red, wood_color):
        x, y, z = points.transpose(2, 0, 1)
        line = red & (abs(z - (self.TABLE_Z + .002)) < .003)
        self.line_x = np.median(x[line])
        self.sign = 1 if self.line_x > 0 else -1
        self.side = "right" if self.sign == 1 else "left"
        self.home = {s: list(obs["endpose"][s]) for s in ("left", "right")}
        self.mid_y = np.median(y[line & (abs(x - self.line_x) < .008)])

        # Sample the middle of the ramp surface just inside the lip, clear of
        # the side rails. Add one ball radius to get the interception height.
        lip_x = self.line_x - self.sign * .054
        lip = ((abs(x - lip_x) < .007) & (abs(y - self.mid_y) < .065)
               & (z > .76) & (z < .97))
        self.hit_z = (np.median(z[lip]) if lip.any() else .854) + .018

        # The wooden handle extends along -y. Its rear tip remains visible
        # from above even when the resting gripper obscures most of the disc.
        exit_side = x * self.sign > .10
        wood = wood_color & (abs(z - .815) < .005) & (y < -.14) & exit_side
        if wood.sum() > 5:
            bat_x = np.median(x[wood])
            shaft = wood & (abs(x - bat_x) < .013)
            rear_y = np.percentile(y[shaft], 2) - .001
        else:
            face = red & (z > .758) & (z < .89) & (y < -.09) & exit_side
            bat_x = np.median(x[face]) if face.any() else self.line_x + self.sign * .064
            rear_y = (np.median(y[face]) if face.any() else -.17) - .15

        self.pick = np.array([bat_x, rear_y + .048, .928])
        self.resting_disc = np.array([bat_x, rear_y + .151, .818])

    def _target(self, pos):
        if self.phase == "approach":
            if np.linalg.norm(pos - self.pick) >= .008:
                return self.pick, 1.0
            self.phase = "close"

        if self.phase == "close":
            self.close_steps += 1
            if self.close_steps >= 5:
                self.disc_offset = self.resting_disc - pos
                self.phase = "lift"
            return self.pick, 0.0

        if self.phase == "lift":
            target = self.pick + [0, 0, .09]
            if pos[2] > target[2] - .012:
                self.phase = "block"
            return target, 0.0

        lane_y = np.median(self.ball_y) if self.ball_y else self.mid_y
        disc = np.array([self.line_x, lane_y, self.hit_z])
        return disc - self.disc_offset, 0.0

    def act(self, obs: dict) -> dict:
        cam = obs["cameras"]["head_camera"]
        first_frame = self.rays is None
        points = self._world_points(cam)
        x, y, z = points.transpose(2, 0, 1)
        r, g, b = cam["rgb"].astype(float).transpose(2, 0, 1)
        red = (r > 1.6 * g) & (r > 1.6 * b) & (r > 100)
        if first_frame:
            wood_color = (r > 1.10 * g) & (g > 1.18 * b)
            self._locate_station(obs, points, red, wood_color)

        # Measure the visible surface of the ball upstream of the bat. The
        # camera looks from -y, so the surface is slightly nearer than its centre.
        if len(self.ball_y) < 50:
            upstream = (x - self.line_x) * self.sign < -.09
            ball = red & upstream & (z > .763) & (z < 1.15) & (abs(y - self.mid_y) < .29)
            if ball.sum() >= 7:
                self.ball_y.append(float(np.median(y[ball])) + .004)

        pos = np.array(obs["endpose"][self.side][:3])
        target, grip = self._target(pos)
        delta = target - pos
        dest = pos + delta * min(1, .06 / max(1e-8, np.linalg.norm(delta)))
        action = []
        for side in ("left", "right"):
            if side == self.side:
                action.extend([*dest, *self.DOWN, grip])
            else:
                action.extend([*self.home[side], 1.0])
        return {"type": "ee", "action": action}
