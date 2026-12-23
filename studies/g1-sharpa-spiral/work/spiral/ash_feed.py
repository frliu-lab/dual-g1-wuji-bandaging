"""Iterative feedforward for left-hand unloading from a prior pair of rollouts.

The two elmd0 traces are fixed training inputs. Only the motor torques of
the subsequent simulation change. No access to its future motion is needed.
"""
import argparse
import hashlib
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d

ROOT = Path(__file__).resolve().parents[2] / 'outputs/video_retarget/feed'
BASE = 'elmd0'
# Digests of 500 Hz left-hand angles and the original complete simulations.
INPUTS = (
    ('', 'a2b79d9228ace2b600e1bf3d64ee17eb69285f865c5ae7c68caac47f703f1dcd',
     '0b8301e325bc935becaa905c995cfa04a569e48f737bcc9e5d6a59c8528bae4e'),
    ('Half', 'bd4b6b56de85d91af859167d521fe77942edaab410720e983d63640d2e0ae17e',
     '2f04d79292e4cb1f5463adb7dc7f495a354e9b5d0bec794c37b132a915d5335e'),
)
HZ = 500
CENTERS = (6.40, 10.40)
SIGMA = 2.0  # samples


def training_angles(raw=False):
    angles = []
    for suffix, expected, digest in INPUTS:
        name = BASE + suffix
        with np.load(ROOT/(BASE+'_left'+suffix+'.npz'), allow_pickle=False) as data:
            q = data[name]
        if q.shape != (16001,22) or hashlib.sha256(q.tobytes()).hexdigest() != expected:
            raise ValueError('elmd0 input mismatch: '+name)
        if raw:
            path = ROOT/(name+'.npz')
            with path.open('rb') as stream:
                if hashlib.file_digest(stream, 'sha256').hexdigest() != digest:
                    raise ValueError('unexpected source recording: '+name)
            with np.load(path, allow_pickle=False) as data:
                np.testing.assert_array_equal(data['q'][:,36:58], q)
                np.testing.assert_allclose(data['t']+5.60, np.arange(len(q))/HZ, atol=1.e-10, rtol=0.)
        angles.append(q)
    return .5*(angles[0]+angles[1])


def smooth(t):
    u = np.clip(t, 0., 1.)
    return u**3*(10.+u*(-15.+6.*u))


def learning_curve():
    """Reject slow drift with a double high pass. Window the learned offsets."""
    q = training_angles()[:, :13]
    low = gaussian_filter1d(q, SIGMA, axis=0)
    error = (low-q)+(low-gaussian_filter1d(low, SIGMA, axis=0))
    # 308 ms including zero padding. Keep thumb/index/middle only.
    idx = np.arange(-15,140)
    t = idx/HZ
    mask = smooth((t+.024)/.044)*smooth((.270-t)/.058)
    return t, np.stack([mask[:,None]*error[round(t0*HZ)+idx] for t0 in CENTERS])


class ReleaseFeed:
    """Add learned torque before motor clipping. Times are relative to pickup."""

    def __init__(self, dt, gain):
        if dt not in (.0005, .00025) or not 0. <= gain <= 1.:
            raise ValueError('unexpected release feed clock or gain')
        self.dt = dt
        self.gain = gain
        self.windows = []
        if not gain:
            return
        t, curves = learning_curve()
        ticks = np.arange(round(t[0]/dt), round(t[-1]/dt)+1)
        for t0, curve in zip(CENTERS, curves, strict=True):
            q = gain*CubicSpline(t, curve, bc_type='clamped')(ticks*dt)
            q[(ticks*dt <= -.024) | (ticks*dt >= .270)] = 0.
            # Match semi-implicit stepping exactly, including the one-tick lead.
            # Integrated reference acceleration has zero impulse and first moment.
            vel = np.diff(q, axis=0, prepend=q[:1])/dt
            acc = np.diff(vel, axis=0, append=vel[-1:])/dt
            first = round(t0/dt)+int(ticks[0])
            self.windows.append((first, q, vel, acc))

    def adjust(self, t, act, block, kd, kp):
        """Use the actual finger inertia and servo gains, before torque limits."""
        if not self.windows or not (6.369 < t < 6.679 or 10.369 < t < 10.679):
            return
        first, offset, velocity, acceleration = self.windows[int(t>9.)]
        j = round(t/self.dt)-first
        if 0 <= j < len(offset):
            act[22:] += block[22:,22:35] @ acceleration[j]
            act[22:35] += kd[22:35]*velocity[j] + kp[22:35]*offset[j]


def check(raw=False):
    if raw:
        training_angles(raw=True)
    for dt in (.0005,.00025):
        ctrl = ReleaseFeed(dt,.2)
        block = np.eye(44)
        kd, kp = np.arange(44)*.01, np.arange(44,dtype=float)
        for first,q,v,a in ctrl.windows:
            np.testing.assert_allclose(np.cumsum(a,axis=0)*dt,np.vstack([v[1:],v[-1:]]),atol=1.e-12,rtol=0.)
            np.testing.assert_allclose(np.cumsum(v,axis=0)*dt,q,atol=1.e-12,rtol=0.)
            np.testing.assert_array_equal(q[[0,-1]],0.)
            np.testing.assert_array_equal(v[[0,-1]],0.)
            for j in range(-1,len(q)+1):
                act = np.zeros(44)
                ctrl.adjust((first+j)*dt,act,block,kd,kp)
                expected = np.zeros(44)
                if 0 <= j < len(q):
                    expected[22:35] = a[j]+kd[22:35]*v[j]+kp[22:35]*q[j]
                np.testing.assert_allclose(act,expected,rtol=1.e-12,atol=1.e-12)
            print(dt, first*dt, 'gain .20 max rad / rad s^-2', float(abs(q).max()), float(abs(a).max()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--raw', action='store_true')
    check(parser.parse_args().raw)
