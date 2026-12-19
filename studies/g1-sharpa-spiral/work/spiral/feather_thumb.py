"""Small thumb rotation at fixed pad centre. Only modifies a servo target."""
import numpy as np
import mujoco as mj
from winding_support import smooth

def turn(t, degrees):
    return np.deg2rad(degrees)*smooth((t-6.78)/.155)*smooth((7.46-t)/.235)

class PadRotation:
    def __init__(self,m,qidx,geom):
        self.m=m
        self.buf=mj.MjData(m)
        self.g=int(geom)
        self.hand=qidx
        self.thumb=qidx[36:41]
        self.dofs=m.jnt_dofadr[np.searchsorted(m.jnt_qposadr,self.thumb)]
        self.J=np.empty((3,m.nv))
        self.direction=np.array([.36,-.30,.49,.66,-1.])

    def project(self,q,delta,angle):
        if angle==0.:return
        m,b,g=self.m,self.buf,self.g
        b.qpos[self.hand]=q+delta
        def pos():
            mj.mj_kinematics(m,b)
            body=m.geom_bodyid[g]
            return b.xpos[body]+b.xmat[body].reshape(3,3)@m.geom_pos[g]
        start=pos()
        b.qpos[self.thumb]+=angle*self.direction
        for _ in range(7):
            p=pos()
            if np.linalg.norm(start-p)<1e-10:break
            mj.mj_comPos(m,b)
            mj.mj_jac(m,b,self.J,None,p,m.geom_bodyid[g])
            b.qpos[self.thumb]+=np.linalg.lstsq(self.J[:,self.dofs],start-p,rcond=1e-8)[0]
        if np.linalg.norm(start-pos())>1e-7:raise ValueError('thumb projection failed')
        delta[36:41]=b.qpos[self.thumb]-q[36:41]

