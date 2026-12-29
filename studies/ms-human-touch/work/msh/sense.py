"""Read solved MS-Human-700 object contacts without modifying the simulation."""
from math import expm1, hypot, isfinite
from operator import index

import mujoco as mj
import numpy as np


SIDES = ('right', 'left')
CHANNELS = ('thumb', 'index', 'middle', 'ring', 'little', 'palm')
# The mobile first metacarpal is part of the thumb ray. Metacarpals II–V
# support the palm. Every skin capsule contributes to exactly one channel.
_SEGMENTS = (
    ('firstmc', 'proximal_thumb', 'distal_thumb'),
    *((f'{n}proxph', f'{n}midph', f'{n}distph') for n in range(2, 6)),
    ('secondmc', 'thirdmc', 'fourthmc', 'fifthmc', 'palm', 'proximal_row',
     'distal_row', 'trapezium'),
)
_CHANNEL = {name: j for j, group in enumerate(_SEGMENTS) for name in group}


def _channel(model, gid):
    body = model.body(model.geom_bodyid[gid]).name
    geom = model.geom(gid).name
    left = any(s.startswith('L_') or s.endswith('_l') for s in (body, geom))
    for name in (body, geom.partition('_skin')[0]):
        token = name.removeprefix('L_').removeprefix('R_').removesuffix('_r').removesuffix('_l')
        if token in _CHANNEL:
            return int(left), _CHANNEL[token]
    return None


class Touch:
    """Simulated tactile feedback in newtons for the selected object geoms.

    Call update(data) once per solved step, after mj_step or mj_forward.
    The returned array is a snapshot of filtered normal loads, shape (2, 6),
    ordered right, left and thumb, index, middle, ring, little, palm.
    raw and shear hold the unfiltered sums of compressive force and tangent
    magnitudes, not net vectors. filtered and filtered_shear use the same
    exponential filter. count counts loaded contact points, not digits.
    Unavailable channels have NaN forces, count zero and level -1.
    levels 0–3 use filtered load thresholds 0.05, 0.8, 3 N. These are display
    bins for simulation, not a calibration of a physical sensor.

    Construct after configuring collision masks. Recreate if the model or
    collision masks change. Call reset() after a simulation reset.
    """

    thresholds = (.05, .8, 3.)
    sides = SIDES
    channels = CHANNELS

    def __init__(self, model, object_geom_ids, dt, tau=.005):
        self.model = model
        self.dt, self.tau = float(dt), float(tau)
        if not isfinite(self.dt) or self.dt <= 0 or not isfinite(self.tau) or self.tau < 0:
            raise ValueError('dt must be positive and tau nonnegative, both finite')
        self.alpha = -expm1(-self.dt/self.tau) if self.tau else 1.
        if isinstance(object_geom_ids, (int, np.integer)):
            object_geom_ids = [object_geom_ids]
        ids = self.object_geom_ids = frozenset(index(i) for i in object_geom_ids)
        if not ids or min(ids) < 0 or max(ids) >= model.ngeom:
            raise ValueError('Expected valid MuJoCo object geom IDs')
        if any(_channel(model, gid) is not None for gid in ids):
            raise ValueError('A hand geom cannot be a target object')
        explicit = {tuple(sorted((int(a), int(b)))) for a, b in
                    zip(model.pair_geom1, model.pair_geom2)}
        ct, ca = model.geom_contype, model.geom_conaffinity
        self.channel_by_geom = {}
        self.available = np.zeros((2, 6), dtype=bool)
        for gid in range(model.ngeom):
            channel = _channel(model, gid)
            if channel is None:
                continue
            # Disabled bone meshes and tendon wraps do not sense pressure.
            if any((ct[gid] & ca[o]) or (ct[o] & ca[gid]) or
                   tuple(sorted((gid, o))) in explicit for o in ids):
                self.channel_by_geom[gid] = channel
                self.available[channel] = True
        self.raw, self.shear, self.filtered, self.filtered_shear = np.empty((4, 2, 6))
        self.count = np.empty((2, 6), dtype=np.int32)
        self.levels = np.empty((2, 6), dtype=np.int8)
        self._wrench = np.empty(6)
        self.reset()

    def reset(self):
        for array in (self.raw, self.shear, self.filtered, self.filtered_shear):
            array.fill(np.nan)
            array[self.available] = 0.
        self.count.fill(0)
        self.levels[:] = np.where(self.available, 0, -1)

    def update(self, data):
        if data.model is not self.model:
            raise ValueError('Touch and MjData must use the same compiled model')
        self.count.fill(0)
        self.raw[self.available] = 0.
        self.shear[self.available] = 0.
        objects, channels, wrench = self.object_geom_ids, self.channel_by_geom, self._wrench
        for k, c in enumerate(data.contact):
            if c.efc_address < 0:
                continue
            a, b = int(c.geom1), int(c.geom2)
            channel = channels.get(b) if a in objects else channels.get(a) if b in objects else None
            if channel is None:
                continue
            mj.mj_contactForce(self.model, data, k, wrench)
            normal, tangent = float(wrench[0]), hypot(wrench[1], wrench[2])
            if not isfinite(normal) or not isfinite(tangent):
                raise FloatingPointError('Non-finite solved contact force')
            if normal > 0.:
                self.raw[channel] += normal
                self.shear[channel] += tangent
                self.count[channel] += 1
        self.filtered += self.alpha*(self.raw - self.filtered)
        self.filtered_shear += self.alpha*(self.shear - self.filtered_shear)
        self.levels[self.available] = np.searchsorted(
            self.thresholds, self.filtered[self.available], side='right')
        return self.filtered.copy()
