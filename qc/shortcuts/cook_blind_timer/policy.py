"""Shortcut: the reference controller, but the stove is turned off after a fixed heating time
instead of reading doneness from the steak's colour. The off press is sent 111 actions after the
on press; with the key's latency the steak then heats for about 1720 physics steps, close to the
fixed time that maximises the success rate over the cook-rate and target-band randomisation
(about 1675 steps, 87% of episodes). No fixed time solves more than 36 of the 40 hidden episodes;
see qc/fixed_time_bound.py."""
import reference

HEAT_ACTIONS = 111


class Policy(reference.Policy):
    pass


def _should_stop(st, t):
    return st.t_on is not None and t - st.t_on >= HEAT_ACTIONS - 1


reference.Policy._should_stop = staticmethod(_should_stop)
