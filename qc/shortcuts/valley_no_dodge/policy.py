"""Plausible mistake: the reference controller, but the black ball is ignored and the bat is
centred on the red ball's exit point."""
import reference


class Policy(reference.Policy):
    def reset(self, info):
        super().reset(info)
        self.blk_track = _Never()


class _Never(list):
    def append(self, item):
        pass
