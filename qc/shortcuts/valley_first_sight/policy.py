"""Plausible mistake: the reference controller, but the red ball's lateral position is taken from
its first sightings on the ramp and never updated (right for a ball rolling straight, wrong once it
bounces off a rail)."""
import numpy as np

import reference


class Policy(reference.Policy):
    def _predict(self, track):
        if not track:
            return None
        first = np.array(track[:5])
        ze = self.exit_z if self.exit_z is not None else float(first[-1, 3])
        return float(first[:, 2].mean()), ze
