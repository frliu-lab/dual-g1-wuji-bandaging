"""Refine distal thumb orientation while keeping the pad centre on target.

The geometrical fit uses a previously simulated trajectory. Actual reaction
forces, positions and contacts have to be recomputed in a new rollout.
"""
import numpy as np
from feed_pose import DEST,window
from feed_sim import m,d,mj,qidx,padids,bodies

def fit(key,angle):
    t=np.arange(801)/25
    base=np.load(DEST/'sweep2_ref.npz')['dq']
    source=np.load(DEST/'land2.npz')['body_q'][::20]
    turn=angle*window(t,7.55,7.94,8.16,8.66)+.018*window(t,12.23,12.49,12.67,12.99)
    q=qidx[36:41]
    dofs=m.jnt_dofadr[np.searchsorted(m.jnt_qposadr,q)]
    for j in np.nonzero(turn)[0]:
        def centre():
            mj.mj_fwdPosition(m,d)
            return d.geom_xpos[padids.ravel()[3]].copy()
        d.qpos[:]=source[j]
        start=centre()
        vec=np.array([.022,-.13,.55,.17,-1.]) if t[j]<10. else np.array([.36,-.30,.49,.66,-1.])
        d.qpos[q]+=vec*turn[j]
        for _ in range(6):
            gap=start-centre()
            if np.linalg.norm(gap)<1.e-9:break
            J=np.empty((3,m.nv))
            mj.mj_jac(m,d,J,None,centre(),bodies.ravel()[3])
            d.qpos[q]+=np.linalg.lstsq(J[:,dofs],gap,rcond=1.e-8)[0]
        assert np.linalg.norm(start-centre())<1.e-7
        base[j,36:41]=d.qpos[q]-source[j,q]
    np.savez_compressed(DEST/(key+'_ref.npz'),t=t,dq=base)
    print(key,base[201,36:41].round(4))
if __name__=='__main__':
    for name,angle in [('art1',.073),('art2',.108)]:
        fit(name,angle)
