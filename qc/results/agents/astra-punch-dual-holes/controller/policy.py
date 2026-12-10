"""Operate each key when the leading edge of a card reaches its punch."""

import numpy as np


# Heights and XY positions are in the station's world frame, in metres.
CARD_HEIGHT = 0.764
BELT_HEIGHT = 0.756
BELT_Y = -0.050
KEY_Y = 0.080
KEY_X = (-0.260, 0.260)
DOWNWARD = (0.5, -0.5, 0.5, 0.5)
PRESS_HEIGHT = 0.895
RELEASE_HEIGHT = 0.982
HOLD_STEPS = 8


class Policy:
    def reset(self, info: dict) -> None:
        self.windows = []
        self.armed = [True, True]
        self.last_press = [-100, -100]

    def _locate_windows(self, camera):
        # Intersect pixel rays with the plane of the cards. Keep the few rays
        # near each head so subsequent frames need only sparse depth reads.
        intr = camera["intrinsic_cv"]
        extr = camera["extrinsic_cv"]
        row, col = np.indices(camera["depth"].shape)
        pixels = np.stack((col + 0.5, row + 0.5, np.ones_like(row)), axis=-1)
        rays = pixels @ np.linalg.inv(intr).T @ extr[:, :3]
        self.origin = -extr[:, :3].T @ extr[:, 3]
        distance = (CARD_HEIGHT - self.origin[2]) / rays[..., 2]
        plane = self.origin + rays * distance[..., None]

        for strip_x in (-0.188, 0.188):
            # The strip is 12 mm downstream of the punch center. When a
            # leading edge gets here the card already overlaps the punch.
            nearby = (abs(plane[..., 0] - strip_x) < 0.011) & (
                abs(plane[..., 1] - BELT_Y) < 0.031
            )
            index = np.nonzero(nearby)
            self.windows.append((index, rays[index], strip_x))

    def act(self, obs: dict) -> dict:
        camera = obs["cameras"]["head_camera"]
        if not self.windows:
            self._locate_windows(camera)

        step = obs["step"]
        action = []
        for side, (index, rays, strip_x) in enumerate(self.windows):
            depth = camera["depth"][index]
            x, y, z = (self.origin + rays * depth[:, None]).T
            strip = (abs(x - strip_x) < 0.006) & (abs(y - BELT_Y) < 0.024)
            card_pixels = np.count_nonzero(strip & (abs(z - CARD_HEIGHT) < 0.002))
            belt_pixels = np.count_nonzero(strip & (abs(z - BELT_HEIGHT) < 0.002))

            if self.armed[side] and card_pixels >= 10 and step >= 12:
                self.last_press[side] = step
                self.armed[side] = False
            elif step - self.last_press[side] >= HOLD_STEPS and belt_pixels >= 28:
                # The exposed belt between cards resets this key independently.
                self.armed[side] = True

            pressing = step - self.last_press[side] < HOLD_STEPS
            height = PRESS_HEIGHT if pressing else RELEASE_HEIGHT
            action.extend((KEY_X[side], KEY_Y, height, *DOWNWARD, 0.0))

        return {"type": "ee", "action": action}
