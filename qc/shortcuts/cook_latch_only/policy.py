"""Plausible mistake: the reference controller, but every mode is treated as a latching key
(press once to start, press again to stop). Correct for default/opt2, wrong for the hold-to-cook
modes, where the stove is only on while the key is held."""
import reference


class Policy(reference.Policy):
    def reset(self, info):
        super().reset(info)
        self.hold = False
