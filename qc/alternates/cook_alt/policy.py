"""Alternative valid controller for cook_meat, to check the verifier does not depend on details
of the reference. It reuses the reference's scene perception and pick-and-place sequence, with
different heights for grasping, placing and pressing; doneness comes from the steak's G/R colour
ratio through a fixed calibration with a fixed stop threshold, instead of the reference's G-R
feature with a doneness-vs-time fit and one-step look-ahead."""
import numpy as np

import reference

reference.SAFE_Z, reference.GRASP_Z, reference.PLACE_Z = 1.03, 0.915, 0.935
reference.KEY_HOVER_Z, reference.KEY_PRESS_Z = 0.97, 0.905
RATIO_RAW, RATIO_SLOPE = 0.372, 0.62    # G/R of the raw steak, and its change per unit doneness
STOP_AT = 0.475


class Policy(reference.Policy):
    def _doneness(self, obs, st):
        cam = obs["cameras"]["head_camera"]
        P = self._world(cam)
        rgb = cam["rgb"].astype(np.float32)
        R, G, B = rgb[..., 0], rgb[..., 1], rgb[..., 2]
        near = np.hypot(P[..., 0] - st.bowl[0], P[..., 1] - st.bowl[1]) < 0.07
        meat = near & (P[..., 2] > 0.752) & (R > 70) & (R - G > 15) & (R - B > 25)
        if meat.sum() < 20:
            return None
        ratio = float(np.median(G[meat] / R[meat]))
        return (ratio - RATIO_RAW) / RATIO_SLOPE, ratio, int(meat.sum())

    @staticmethod
    def _should_stop(st, t):
        last = [d for _, d in st.samples[-2:]]
        return len(last) == 2 and min(last) >= STOP_AT
