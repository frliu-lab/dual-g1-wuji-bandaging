"""Forward dynamics without tool pose input beyond the initial state."""
import numpy as np, ctypes as ct
from pathlib import Path
lib=ct.CDLL(str(Path(__file__).with_name('touchshear.dll')))
D=ct.c_double;I=ct.c_int;P=ct.c_void_p
lib.init.argtypes=[P,P,P]
lib.rollout.argtypes=[P,P,P,D,I,P,D,D,P,I]
class Cutter:
    def __init__(self,dt,C,R,pads,mass=.038,mu=.78):
        self.s=np.zeros(100)
        self.dt=dt
        self.mass=mass;self.mu=mu
        frame=np.ascontiguousarray(np.vstack([C,R.T]),dtype=float)
        pads=np.ascontiguousarray(pads,dtype=float)
        lib.init(self.s.ctypes.data,frame.ctypes.data,pads.ctypes.data)
        self.forces=np.zeros(4);self.out=np.zeros(59)
    def advance(self,pads,spin,load=0.,push=None):
        assert pads.flags.c_contiguous and pads.dtype==np.float64 and pads.shape==(3,3)
        self.forces[0]=load
        if push is not None:self.forces[1:]=push
        lib.rollout(self.s.ctypes.data,pads.ctypes.data,spin.ctypes.data,self.dt,round(self.dt*24000),self.out.ctypes.data,self.mass,self.mu,self.forces.ctypes.data,1)
        return self.out
    def batch(self,pads,spin,loads):
        p=np.ascontiguousarray(pads,dtype=float)
        f=np.ascontiguousarray(loads,dtype=float)
        assert p.shape==(len(p),3,3) and f.shape==(len(p),4)
        out=np.zeros((len(p),59))
        lib.rollout(self.s.ctypes.data,p.ctypes.data,spin.ctypes.data,self.dt,round(self.dt*24000),out.ctypes.data,self.mass,self.mu,f.ctypes.data,len(p))
        return out

