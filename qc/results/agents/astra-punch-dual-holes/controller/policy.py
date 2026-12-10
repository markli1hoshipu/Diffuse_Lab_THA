"""Dual card-punch controller using depth feedback at each punch head."""

import numpy as np


SIDES = ("left", "right")
CARD_TOP_Z = 0.7647

# Joint targets calibrated at this station, one row per arm. The approach
# waypoint clears the punch housing. Both vertical strokes keep the jaws shut.
APPROACH = np.array([
    [-1.50825, -1.92113, -1.09071, -1.70055, 1.57080, 0.06254],
    [-1.42492, -1.90665, -1.11469, -1.69104, 1.57080, 0.14587],
])
RELEASE = np.array([
    [-1.47281, -2.19686, -1.16981, -1.34572, 1.57079, 0.09799],
    [-1.36139, -2.18714, -1.18582, -1.33942, 1.57079, 0.20941],
])
PRESS = np.array([
    [-1.47281, -2.32018, -1.33376, -1.05844, 1.57079, 0.09799],
    [-1.36139, -2.31196, -1.34895, -1.05148, 1.57079, 0.20941],
])


class Policy:
    def reset(self, info: dict) -> None:
        self.regions = []
        self.covered_frames = [0, 0]
        self.last_press = [-100, -100]

    def _locate_heads(self, camera):
        depth = camera["depth"]
        intr = camera["intrinsic_cv"]
        ext = camera["extrinsic_cv"]
        v, u = np.indices(depth.shape)
        rays = np.stack(((u - intr[0, 2]) / intr[0, 0],
                         (v - intr[1, 2]) / intr[1, 1],
                         np.ones_like(u)), axis=-1)
        world_rays = rays @ ext[:, :3]
        origin = -ext[:, 3] @ ext[:, :3]
        surface = origin + world_rays * depth[:, :, None]

        # Intersect each camera ray with the plane of an unpunched card.
        card_depth = (CARD_TOP_Z - origin[2]) / world_rays[:, :, 2]
        card_plane = origin + world_rays * card_depth[:, :, None]
        for nominal_x in (-0.196, 0.196):
            head_top = ((abs(surface[:, :, 0] - nominal_x) < 0.04)
                        & (abs(surface[:, :, 1] + 0.05) < 0.04)
                        & (abs(surface[:, :, 2] - 0.958) < 0.004))
            if np.count_nonzero(head_top) >= 8:
                x, y = np.median(surface[head_top, :2], axis=0)
            else:
                x, y = nominal_x, -0.05
            # Use the near half of the lane; the punch itself can hide its
            # far edge. Bound the estimate when only one face of the head shows.
            y = np.clip(y, -0.055, -0.045) - 0.006
            patch = ((abs(card_plane[:, :, 0] - x) < 0.010)
                     & (abs(card_plane[:, :, 1] - y) < 0.009))
            self.regions.append((np.where(patch), card_depth[patch]))

    def act(self, obs: dict) -> dict:
        camera = obs["cameras"]["head_camera"]
        if not self.regions:
            self._locate_heads(camera)

        step = obs["step"]
        action = []
        for i, side in enumerate(SIDES):
            pixels, expected_depth = self.regions[i]
            depth_error = camera["depth"][pixels] - expected_depth
            paper = np.count_nonzero(abs(depth_error) < 0.002)
            # Belt, paper, and punch mark all lie within 12 mm of the paper
            # plane. Exclude pixels occluded by a wrist or the punch housing.
            visible = np.count_nonzero(abs(depth_error) < 0.012)
            if paper >= 5 and paper >= 0.84 * visible:
                self.covered_frames[i] += 1
            else:
                self.covered_frames[i] = 0

            # The raised punch mark falls outside the paper depth band. A
            # missed stroke leaves paper visible and can be retried on release.
            if step > 30 and step - self.last_press[i] >= 15 and self.covered_frames[i] >= 4:
                self.last_press[i] = step
            if step < 12:
                goal = APPROACH[i]
            elif step - self.last_press[i] < 8:
                goal = PRESS[i]
            else:
                goal = RELEASE[i]

            current = np.asarray(obs["qpos"][side + "_arm"])
            offset = goal - current
            # Limit the largest joint increment and synchronize the other joints.
            scale = 0.072 / max(0.072, np.max(abs(offset)))
            action.extend((current + scale * offset).tolist())
            action.append(0.0)

        return {"type": "qpos", "action": action}
