from grip_pose import stock,palm,GEOMS,OUT
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
def arm(m,d,C,A,offset,prev=None):
    j=m.eq_obj1id[:13]
    def setq(u):
        d.qpos[10:12]=u[:2]
        d.qpos[13:18]=u[2:]
        v=d.qpos[m.eq_obj2id[:13]]
        d.qpos[j]=m.eq_data[:13,1]*v+m.eq_data[:13,2]*v*v
        mj.mj_kinematics(m,d)
    def cost(u):
        setq(u)
        P,B=palm(d)
        return np.r_[1000*(P+B@offset-C),130*Rotation.from_matrix(B.T@A).as_rotvec(),.6*(u-u0)]
    ids=[10,11,13,14,15,16,17]
    u0=np.array([.7,.55,.65,1.2,1.22,.1,-.15]) if prev is None else prev[ids]
    lo,hi=m.jnt_range[ids].T
    res=least_squares(cost,u0,bounds=(lo+.035,hi-.035),max_nfev=100,ftol=1e-7)
    setq(res.x)
    return d.qpos[:20].copy(),res.fun[:6]
def basis(pitch,yaw=0,bank=0):
    return Rotation.from_euler('zyx',[yaw,pitch,bank]).as_matrix()@np.array([[0,-1,0],[1,0,0],[0,0,1]])

RADIUS=.024
HALF=.1
CENTER=np.array([.404,0.,1.00])
SIDE=.058
AXIS=np.array([0.,1.,0.])
MASS=.11
def finger(m,d,A,offset,side,debug=False):
    ids=np.array([m.geom(g).id for g in GEOMS])
    active=np.delete(np.arange(20,42),17)
    lo,hi=m.jnt_range[active].T
    def get(u):
        d.qpos[active]=u
        d.qpos[37]=2.72*d.qpos[32]
        mj.mj_fwdPosition(m,d)
        P,B=palm(d)
        L=B@A.T
        r=(d.geom_xpos[ids]-P)@L-A@offset
        r[:,1]-=side
        v=(d.geom_xmat[ids].reshape(-1,3,3)[:,:,2]@L)*m.geom_size[ids,1,None]
        ext=np.concatenate([(r-v)[:,None],(r+v)[:,None]],axis=1)
        mid=r[:,[0,2]]
        half=v[:,[0,2]]
        s=np.clip(-np.sum(mid*half,axis=1)/np.maximum(np.sum(half*half,axis=1),1.e-16),-1,1)
        near=mid+s[:,None]*half
        gap=(np.linalg.norm(near,axis=1)-m.geom_size[ids,0]-RADIUS)*1000
        return gap.reshape(5,3),near[2::3]*1000,ext*1000
    res=[]
    for opened in (False,True):
        guide=np.array([.16,.36,.27,.19,.09,.44,.80,.48,0,.51,.75,.45,.024,-.03,.44,.70,.46,-.04,.27,.56,.47])
        if opened:
            guide=res[0][np.delete(np.arange(22),17)]
            guide[[0,2,5,9,14,18]]-=.09
        def cost(u):
            g,n,e=get(u)
            zmin=e[:,:,2].min(axis=1)-m.geom_size[ids,0]*1000
            ymax=e[:,:,1].max(axis=1)+m.geom_size[ids,0]*1000
            ymin=e[2::3,:,1].min(axis=1)
            near_y=e[5::3,:,1]
            spacing=near_y[:-1].min(axis=1)-near_y[1:].max(axis=1)
            return np.r_[np.minimum(spacing-18.,0.)*1.3,3.*(g[:,2]-(6. if opened else 0.)),np.minimum(g[:,:2]-(5. if opened else 1.6),0.).ravel()*2.,
                  np.minimum(zmin+20,0.)*3.,np.maximum(ymax+2.,0.)*2.,np.minimum(ymin+94.,0.)*1.3,
                  (n[:,1]-np.array([-2.,-2.,-3.,-2.,2.]))*([.06]*5 if opened else [.43,.48,.44,.36,.25]),
                  (u-guide)*np.array([4,3,3,2]+[8,3,3,3]*2+[14]+[8,3,3,3]*2)]
        sol=least_squares(cost,guide,bounds=(lo+.012,hi-.012),max_nfev=85,ftol=1.e-6)
        g,n,e=get(sol.x)
        if debug:print('open',opened,'cost',sol.cost,'q',sol.x.round(3),'gaps',g.round(2),'near',n.round(2),'y',e[2::3,:,1].round(1),'minz',e[:,:,2].min())
        res.append(d.qpos[20:42].copy())
    return np.array(res[::-1])

ANGLE=(.49,.16,.08)
OFFSET=np.array([0.,-.091,-.048])

BASE=OUT/'lift'
BASE.mkdir(exist_ok=True)
TRAVEL=.082
def design(angle=ANGLE,offset=OFFSET,side=SIDE):
    m,d=stock()
    A=basis(*angle)
    path=[]
    levels=np.linspace(0.,TRAVEL,27)
    for h in levels:
        q,err=arm(m,d,CENTER+[0,-side,h],A,offset,path[-1] if path else None)
        if np.linalg.norm(err)>.1:raise ValueError(('IK residual',err))
        path.append(q)
    ref=finger(m,d,A,offset,side)
    return dict(ref=ref,arm_q=np.array(path),levels=levels,basis=A,offset=offset,side=side)
if __name__=='__main__':
    np.savez(BASE/'design.npz',**design())
