from scene import *
import ctypes as ct
lib=ct.CDLL(str(base/'cloth_feed.dll'))
F=ct.c_double;I=ct.c_int;Ptr=ct.c_void_p
lib.shear.argtypes=[Ptr,F]
lib.loadcell.restype=F
lib.reinforcement.argtypes=[F]*6
lib.activation.argtypes=[F]
lib.pressure.restype=F
lib.nip.argtypes=[F]
lib.cylinder.argtypes=[F]
lib.transport.argtypes=[I]
lib.flap.argtypes=[F]*2
lib.support.argtypes=[F]*4
lib.weave.argtypes=[F]*5
lib.blend.argtypes=[F]*4
lib.init.argtypes=[F]*5
lib.advance.argtypes=[F,I,F,Ptr,Ptr,I,Ptr]
lib.snapshot.argtypes=[Ptr,Ptr]
lib.digits.argtypes=[I,Ptr,Ptr]
basis=np.column_stack([front,axis,up])
class Fabric:
    extra_angle=0.
    def __init__(self,origin,X,stick=85,stretch=1.014):
        self.origin=origin
        rel=X-center
        self.y=axis@rel
        L=rel@radial(origin+np.pi/2)
        self.rows=lib.init(origin,self.y,L,stick,stretch)
        self.cut=-1
        self.departure=None
    def read(self):
        x=np.zeros((160,11,3))
        bonds=np.full((160,11),-1.)
        lib.snapshot(x.ctypes.data,bonds.ctypes.data)
        return x@basis.T+center,bonds
    def step(self,dt,phi,paid,X,A,P,cut=-1,blade=0.):
        n=radial(phi)
        n=n-A*(A@n);n/=np.linalg.norm(n)
        if cut>=0:
            if self.departure is None:self.departure=(n.copy(),A.copy(),paid,phi)
            u,v,s,theta=self.departure
            cross=np.cross(v,A)
            n=u+np.cross(cross,u)+np.cross(cross,np.cross(cross,u))/(1+v@A)
            r=(paid-s)/.027
            n=n*np.cos(r)+np.cross(A,n)*np.sin(r)
            phi=theta;paid=s
        if self.extra_angle and cut<0:
            # Signed angular offset of the peel front around the bare roll.
            # The remaining arc still belongs to the wound layers.
            delta=np.deg2rad(self.extra_angle)
            n=n*np.cos(delta)+np.cross(A,n)*np.sin(delta)
            paid-=.027*delta
        radius=-.027*n
        body=np.ascontiguousarray((X-center)@basis)
        lib.shear(body.ctypes.data,blade)
        end=np.ascontiguousarray((X-center+radius+.0118*np.arange(-5,6)[:,None]*A)@basis)
        pads=np.ascontiguousarray((P-center)@basis)
        data=np.zeros(13)
        if cut>=0 and self.cut<0:self.cut=cut
        self.rows=lib.advance(dt,round(dt*24000),paid-.027*(phi-self.origin),end.ctypes.data,pads.ctypes.data,self.cut,data.ctypes.data)
        force=basis@data[:3]
        torque=np.cross(radius,force)+np.cross(A,basis@data[7:10])+basis@data[10:]
        return force,torque,data[:10]

