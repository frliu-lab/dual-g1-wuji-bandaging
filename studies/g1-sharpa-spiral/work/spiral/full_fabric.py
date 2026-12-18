from scene import *
import ctypes as ct
lib=ct.CDLL(str(base/'whole.dll'))
F=ct.c_double;I=ct.c_int;Ptr=ct.c_void_p
lib.tool.argtypes=[F,F]
lib.loadcell.restype=F
lib.init.argtypes=[F]*5
lib.advance.argtypes=[F,I,F,Ptr,Ptr,I,Ptr]
lib.snapshot.argtypes=[Ptr,Ptr]
lib.digits.argtypes=[I,Ptr,Ptr]
basis=np.column_stack([front,axis,up])
class Fabric:
    def __init__(self,origin,X,stick=85,stretch=1.014):
        self.origin=origin
        rel=X-center
        self.y=axis@rel
        L=rel@radial(origin+np.pi/2)
        self.rows=lib.init(origin,self.y,L,stick,stretch)
        self.cut=-1
    def read(self):
        x=np.zeros((160,11,3))
        bonds=np.full((160,11),-1.)
        lib.snapshot(x.ctypes.data,bonds.ctypes.data)
        return x@basis.T+center,bonds
    def step(self,dt,phi,paid,X,A,P,cut=-1):
        n=radial(phi)
        n=n-A*(A@n);n/=np.linalg.norm(n)
        radius=-.027*n
        end=np.ascontiguousarray((X-center+radius+.0118*np.arange(-5,6)[:,None]*A)@basis)
        pads=np.ascontiguousarray((P-center)@basis)
        data=np.zeros(10)
        if cut>=0 and self.cut<0:self.cut=cut
        self.rows=lib.advance(dt,round(dt*24000),paid-.027*(phi-self.origin),end.ctypes.data,pads.ctypes.data,self.cut,data.ctypes.data)
        force=basis@data[:3]
        torque=np.cross(radius,force)+np.cross(A,basis@data[7:])
        return force,torque,data

