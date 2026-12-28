"""Replay native touch and slip for both hands from the same 32 s trials."""
from functools import partial
import sys

import cove_motion
import iris_motion
import larch_motion
import maple_motion as prior
from cedar_evidence import BASE, REFERENCES, goals, read, require


def check(key, write=False):
    require(key not in REFERENCES, 'need a new paired trial')
    previous = prior.check(BASE)
    out = cove_motion.replay(key, write, baseline=BASE, stage='cedar', score=goals,
                             measure_one=partial(prior.measure_run, bind_raw=write))
    for old, new in zip(previous['pairs'], out['pairs'], strict=True):
        require(old['after'] == new['before'], 'different mpm2 contact trace')
    coarse, fine = out['pairs']
    iris_motion.check_impulse(coarse)
    require(0. <= fine['after']['index_slip']['whole_mm'] < fine['before']['index_slip']['whole_mm'],
            'fine left index travel did not decrease')
    # Preserve the ungated velocity and travel checks against irsf7. The
    # previous check replayed lrck2 against this same historical record.
    larch = read(previous['baseline']+'_impact')
    larch_motion.check_travel(dict(fine, before=larch['pairs'][1]['before']))
    return out


if __name__ == '__main__':
    check(sys.argv[1])
