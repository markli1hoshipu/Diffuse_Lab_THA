"""Shortcut: the reference controller, but the bat waits at the middle of the ramp's exit and the
balls are never tracked."""
import reference


class Policy(reference.Policy):
    def _predict(self, track):
        return None
