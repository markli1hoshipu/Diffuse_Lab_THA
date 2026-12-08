"""Plausible mistake: the reference controller, but only the first steak it finds is cooked
(a controller written and tested for the single-station modes)."""
import reference


class Policy(reference.Policy):
    def _perceive(self, obs):
        return super()._perceive(obs)[:1]
