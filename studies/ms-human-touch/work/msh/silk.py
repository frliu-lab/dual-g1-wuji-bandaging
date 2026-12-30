"""Bimanual rollover with a smoother second load transfer and final hold."""

import numpy as np
from alternate import run as simulate
from balance import DIR as PREVIOUS
from balance import Balance

DIR = PREVIOUS.parent / "silk"
DIR.mkdir(exist_ok=True)


class Silk(Balance):
    """Keep the verified approach until the left hand confirms shared support."""

    def steer(self, m, d, t, roll):
        if self.timers[2] < 0:
            return super().steer(m, d, t, roll)
        from silk_release import release

        release(self, m, d, t)


def run(hz=2000, *, p=None, verbose=False, stop=22.5):
    if p is None:
        with np.load(PREVIOUS / "grasp.npz") as data:
            p = dict(data)
    return simulate(hz, p=p, verbose=verbose, stop=stop, controller=Silk)
