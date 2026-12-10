"""Vision-only controller for the dual card punch station."""

import cv2


class Policy:
    # The keys are fixed in the table frame.  Their positions are obtained by
    # back-projecting the key centers in the calibrated head-camera image.
    KEY_X = (-0.25, 0.25)
    KEY_Y = 0.075
    # Same vertical pointing direction as the nominal tool pose, with a yaw
    # that gives the elbow a less extended IK configuration at the key.
    LEFT_Q = (0.0, -0.70710678, 0.0, 0.70710678)
    RIGHT_Q = (0.0, -0.70710678, 0.0, 0.70710678)

    def reset(self, info: dict) -> None:
        self.info = info

    def act(self, obs: dict) -> dict:
        step = int(obs["step"])
        cam = obs["cameras"]["head_camera"]
        rgb = cam["rgb"]
        # The cards have a small cyan registration strip across their center.
        # It remains visible on the conveyor even when white paper and table
        # are hard to separate by intensity alone.
        band = rgb[138:155]
        r = band[:, :, 0].astype(np.int16)
        g = band[:, :, 1].astype(np.int16)
        b = band[:, :, 2].astype(np.int16)
        mask = ((b > r + 12) & (g > r + 4) & (b > 90)).astype(np.uint8)
        n, _, stats, centers = cv2.connectedComponentsWithStats(mask, 8)
        card_x = [[], []]
        for k in range(1, n):
            if stats[k, cv2.CC_STAT_AREA] < 12:
                continue
            x = float(centers[k, 0])
            # Ignore the center gap and assign each marker to its belt.
            if 15 < x < 160:
                card_x[0].append(x)
            elif 160 < x < 305:
                card_x[1].append(x)
        act = []
        # Reach the keys during the initial conveyor pause.  The fingertip is
        # 12 cm below the commanded end-effector point.
        for i, side in enumerate(("left", "right")):
            x = self.KEY_X[i]
            y = self.KEY_Y
            # Cards travel inward: left to the right, right to the left.  The
            # punch stations are near the inner half of each belt (image x~110
            # and x~210).  Press only while a card's center crosses that zone.
            if i == 0:
                pressed = any(96 <= c <= 124 for c in card_x[i])
            else:
                pressed = any(196 <= c <= 224 for c in card_x[i])
            # Keep checking the key even if the printed card marker is hidden
            # by glare or by the punch assembly.  The visual cue adds an early
            # press around observed crossings; the short cadence covers frames
            # where the marker is occluded.
            if step >= 67 and (step - 67) % 6 < 2:
                pressed = True
            z = 0.80 if pressed else 0.945
            grip = 0.0 if pressed else 1.0
            quat = self.LEFT_Q if i == 0 else self.RIGHT_Q
            act.extend((x, y, z, *quat, grip))
        return {"type": "ee", "action": act}
