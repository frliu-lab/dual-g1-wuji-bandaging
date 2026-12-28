"""Check the two coarse improvements directly on the native hand and force traces."""
from functools import partial
import math
import sys

import cedar_motion as prior
import cove_motion
import iris_motion
import larch_motion
import maple_motion
from willow_evidence import BASE, HZ, REFERENCES, WINDOW, goals, read, require


def check_touch_and_peak(coarse):
    """Cross-check the first loaded native step and the worst of all 22 joints."""
    hz = HZ[0]
    require(coarse['dt_ms'] == 1000. / hz, 'coarse solver clock')
    old, new = (coarse[side] for side in ('before', 'after'))
    for hand in (old, new):
        onset = hand['index_onset']
        profile = hand['fourth_native']
        whole = profile['whole']
        require(hand['hz'] == onset['hz'] == profile['hz'] == hz
                and profile['joints'] == 22 and whole['samples'] == hz
                and (whole['start_s'], whole['end_s']) == WINDOW, 'coarse handoff interval')
        require(hand['index_first_N'] == onset['first_N']
                and hand['index_contact_interruption_ms'] == 0., 'first loaded index sample')
        require(whole['peak'] == max(d['peak'] for d in hand['jerk_rad_s3'].values()),
                'fourth peak across digits')
    require(0. < new['index_first_N'] < old['index_first_N'] < math.inf,
            'coarse first index load did not decrease')
    require(0. < new['fourth_native']['whole']['peak']
            < old['fourth_native']['whole']['peak'] < math.inf,
            'coarse left hand peak did not decrease')


def check(key, write=False):
    require(key not in REFERENCES, 'need a new paired trial')
    previous = prior.check(BASE)
    out = cove_motion.replay(key, write, baseline=BASE, stage='willow', score=goals,
                             measure_one=partial(maple_motion.measure_run, bind_raw=write))
    for old, new in zip(previous['pairs'], out['pairs'], strict=True):
        require(old['after'] == new['before'], 'different cdi0 contact trace')
    coarse, fine = out['pairs']
    check_touch_and_peak(coarse)
    # Reapply Cedar's impulse and slip bounds on the same native records.
    # Its before side is mpm2. The larch before side is irsf7.
    iris_motion.check_impulse(dict(coarse, before=previous['pairs'][0]['before']))
    require(0. <= fine['after']['index_slip']['whole_mm']
            < previous['pairs'][1]['before']['index_slip']['whole_mm'],
            'fine left index travel reached mpm2')
    larch = read(maple_motion.BASE + '_impact')
    larch_motion.check_travel(dict(fine, before=larch['pairs'][1]['before']))
    return out


if __name__ == '__main__':
    check(sys.argv[1])
