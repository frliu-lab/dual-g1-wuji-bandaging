"""Transient preactivation for R5 in the shared tabletop lift.

Run the ordinary tactile muscle allocator first. These bounded, time-varying
excitation residuals counter the rolling couple during early closure. The
knots are calibrated for this grasp. They are not sensor measurements.
"""
import numpy as np
from shared import Shared


# FDSL, FDPL, EDCL, EDM, ADM, ODM, LUML in the verified right-hand model.
DIGIT_MOTORS = np.array([43, 47, 51, 55, 66, 68, 77])
SCALE = np.array([.0018, .0006, .0032, .0024, .0028, .026, .2])
TIMES = np.array([1.604, 1.616, 1.628, 1.636, 1.644, 1.652, 1.660, 1.676])
# Each row is a residual in normalized muscle units. Boundary rows are zero.
RESIDUAL = np.array([
    [0.]*7,
    [1.5117669317265203, -2.073915569347339, 1.0677348759625382, 0.0031832046647619562,
     1.0543175555133597, -0.18351689206317898, 5.303902852203061],
    [0.00002012262247294501, -9.589737424422347, 6.305173100854818, 3.5372474117782398,
     0.007049305136970622, -0.20168452633815323, 1.7671200299159866],
    [0.00043628703779621716, -9.512151082788936, 17.207857492012344, 8.330134205037226,
     0.0000010604757389380375, -0.769261925454679, 1.3333522353667235],
    [2.3691468473238935, 15.17512994901777, 0.0009118278663033998, 0.000051389817727089416,
     3.594612720597478, 4.794685810343859, 1.1558699863378386],
    [16.43614208098973, 14.56020006924308, 0.7830280100691979, 0.13855132140834167,
     8.133195943793872, -3.1125313266320753, 0.7646970140223046],
    [0.08166329474218068, 0.5769887786577476, 0.0015020723394611705, 1e-10,
     0.04473944712998312, -1.4690099539604924, 0.008201765586309686],
    [0.]*7,
])


class Onset(Shared):
    def cycle(self, m, d, t, obs):
        super().cycle(m, d, t, obs)
        if 1.608 <= t < TIMES[-1]:
            i = np.searchsorted(TIMES, t, side='right')
            w = (t-TIMES[i-1]) / (TIMES[i]-TIMES[i-1])
            bias = (1.-w)*RESIDUAL[i-1] + w*RESIDUAL[i]
            d.ctrl[DIGIT_MOTORS] = np.clip(d.ctrl[DIGIT_MOTORS] + SCALE*bias, 0., .89)
