"""Left little finger clearance offsets for the Sharpa ribbon handoff.

Run feed_edge.py to verify the three recorded states and export pinky.npz.
In feed_sim.simulate use gesture='gesture', extra_q='pinky'. This is a
fixed-state sensitivity check, so a fresh coupled simulation is still needed.
"""
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

from feed_pose import sample, window

ROOT = Path(__file__).resolve().parents[2] / 'outputs/video_retarget/feed'
T = np.arange(801)/25


def design():
    # Comfortable additional flexion of MCP/PIP/DIP, in radians. The second
    # pass extends the MCP to leave the other thumb a free crossing path.
    # Return to a light curl with no step between the transfer and hold.
    phases = (
        ((7.20, 7.70, 9.64, 10.38), (.104, .137, .074)),
        ((11.18, 11.70, 12.18, 12.81), (-.060, .124, .092)),
        ((12.18, 12.81, 25.37, 26.08), (.062, .065, .032)),
    )
    coeff = np.zeros((len(T), 58))
    for times, angles in phases:
        coeff[:, [54, 56, 57]] += window(T, *times)[:, None] * angles
    # Cardinal basis gives compact support, even after clamped resampling.
    return sample(coeff)


def evaluate(z, dq, grid=8):
    import bare
    import hand_tool
    from wbc_collision import model as m, buf as d, settools

    if dq.shape != (801, 58) or np.any(dq[:, :53]) or not np.isfinite(dq).all():
        raise ValueError('Expected finite little-finger-only offsets')
    n = len(z['q'])
    if n > 16001 or len(z['web']) != (n + 4)//5:
        raise ValueError('Requires 500 Hz states and 100 Hz cloth data')
    delta = CubicSpline(T, dq[:, 53:], bc_type='clamped')(np.arange(n)*.002)
    finger = z['q'][:, 53:] + delta
    limit = np.minimum(finger-bare.lo[53:], bare.hi[53:]-finger).min()
    if limit < 0:
        raise ValueError('Little finger joint limit exceeded')
    old = bare.m, bare.d
    saved = m.geom_margin.copy()
    size = m.geom_size.copy()
    bare.m, bare.d = m, d
    m.geom_margin[:] = .0015
    records = {}

    def observe(pair, dist, j):
        if pair not in records or dist < records[pair][0]:
            records[pair] = (float(dist), float(j/500))

    try:
        # All recorded joint states, floating base, deformable geometry,
        # roll and scissors trajectories are left in their original frames.
        for j in np.flatnonzero(abs(delta).max(1) > 1.e-10):
            d.qpos[:] = z['body_q'][j]
            settools(m, d, z['tool'][j])
            q = z['q'][j].copy()
            q[53:] = finger[j]
            bare.physical(q, z['x'][j], z['axis'][j])
            for c in d.contact:
                pair = tuple(sorted(bare.label(g) for g in c.geom))
                if any('left_pinky' in p for p in pair) and bare.check(c):
                    observe(pair, c.dist*1000, j)
            if j % 5 == 0:
                k = j//5
                for name, _, _, _, _, gap in hand_tool.closest(
                        m, d, z['web'][k], z['rows'][k], z['logkey'][j, 2],
                        side='left', grid=grid):
                    if 'left_pinky' in name:
                        observe((name, 'cloth'), gap*1000, j)
    finally:
        bare.m, bare.d = old
        m.geom_margin[:] = saved
        m.geom_size[:] = size
    if not records:
        raise ValueError('No proximity candidates for the tested hand')
    # The 2 mm cloth search and 3 mm rigid search censor larger gaps.
    summary = {
        'joint_margin_rad': float(limit),
        'cloth_mm_s': min((v for k, v in records.items() if 'cloth' in k),
                          default=(2., None)),
        'roll_MP_mm_s': records.get(('left_pinky_MP', 'roll'), (3., None)),
        'rigid_mm_s': min((v for k, v in records.items() if 'cloth' not in k),
                          default=(3., None)),
    }
    if min(v[0] for v in records.values()) <= 0 or summary['roll_MP_mm_s'][0] < 1.8:
        raise ValueError(f'Insufficient clearance {summary}')
    return summary


def main():
    dq = design()
    for name in ('gt2', 'gt4', 'nip'):
        with np.load(ROOT/(name+'.npz')) as data:
            print(name, evaluate(dict(data), dq), flush=True)
    np.savez_compressed(ROOT/'pinky.npz', t=T, dq=dq)


if __name__ == '__main__':
    main()

