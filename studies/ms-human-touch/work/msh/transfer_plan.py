"""Place the receiving grip near the roll centre and reserve an upward exit for the donor."""
import numpy as np
from scipy.optimize import least_squares
import mujoco as mj
from lift_plan import CENTER,SIDE,TRAVEL,ANGLE,OFFSET,stock,basis,arm,palm,GEOMS,RADIUS,design,BASE
from muscle import smooth
from lift_scene import make,ARM
DIR=BASE.parent/'transfer'
DIR.mkdir(parents=True,exist_ok=True)

def grasp(m,d,A,offset,side,thumb=-8.,debug=False):
    ids=np.array([m.geom(g).id for g in GEOMS])
    active=np.delete(np.arange(20,42),17)
    lo,hi=m.jnt_range[active].T
    pairs=[(ids[i+j],ids[i+3+k]) for i in (3,6,9) for j in range(3) for k in range(3) if j+k>0]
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
            guide[[0,2,5,9,14,18]]-=.06
        def cost(u):
            g,n,e=get(u)
            zmin=e[:,:,2].min(axis=1)-m.geom_size[ids,0]*1000
            ymax=e[:,:,1].max(axis=1)+m.geom_size[ids,0]*1000
            ymin=e[2::3,:,1].min(axis=1)
            near_y=e[5::3,:,1]
            spacing=near_y[:-1].min(axis=1)-near_y[1:].max(axis=1)
            dist=np.array([mj.mj_geomDistance(m,d,i,j,.004,None)*1000. for i,j in pairs])
            return np.r_[np.minimum(dist-1.65,0.)*3.,np.minimum(spacing-17.0,0.)*1.3,3.*(g[:,2]-((np.array([4.,7.,7.,7.,7.])) if opened else 0.)),np.minimum(g[:,:2]-(5. if opened else 1.6),0.).ravel()*2.,
                  np.minimum(zmin+20,0.)*3.,np.maximum(e[2,:,1].max()-11.,0.)*2.,np.maximum(e[5,:,1].max()-11.,0.)*2.,(e[2,:,1].mean()-thumb)*.6,(e[5,:,1].mean()-(7. if side<.04 else -30.))*.47,np.minimum(ymin+94.,0.)*1.3,
                  (n[:,1]-np.array([-2.,-2.,-3.,-2.,2.]))*([.06]*5 if opened else [.43,.48,.44,.36,.25]),
                  (u-guide)*np.array([4,3,3,2]+[8,3,3,3]*2+[14]+[8,3,3,3]*2)]
        sol=least_squares(cost,guide,bounds=(lo+.012,hi-.012),max_nfev=85,ftol=1.e-6)
        g,n,e=get(sol.x)
        if debug:print('open',opened,'cost',sol.cost,'q',sol.x.round(3),'gaps',g.round(2),'near',n.round(2),'y',e[2::3,:,1].round(1),'minz',e[:,:,2].min())
        res.append(d.qpos[20:42].copy())
    return np.array(res[::-1])


def plan(angle=(.50,.25,.10),side=.024,thumb=-7.,offset=(0.,-.095,-.048)):
    D=.063
    donor=design(angle,offset=np.array(offset),side=D)
    m,d=stock()
    A=basis(*angle)
    ref=grasp(m,d,A,np.array(offset),side,thumb)
    donor['ref']=grasp(m,d,A,np.array(offset),D,-43.)
    path=[]
    for h in donor['levels']:
        q,err=arm(m,d,CENTER+[0,-side,h],A,offset,path[-1] if path else None)
        if np.linalg.norm(err)>.1:raise ValueError(('arm ik',h,err))
        path.append(q)
    exit_path=[donor['arm_q'][-1]]
    for u in np.linspace(0.,1.,41)[1:]:
        up=.078*smooth(u/.83)
        out=.125*smooth((u-.36)/.64)
        q,e=arm(m,d,CENTER+[0.,-D-out,TRAVEL+up],A,offset,exit_path[-1])
        if np.linalg.norm(e)>.2:raise ValueError(('exit ik',u,e))
        exit_path.append(q)
    return dict(**donor,receiver=ref,right_path=np.array(path),withdraw=np.array(exit_path))

def setup(hz,p):
    m,d,ids,roll=make(1./hz,p)
    d.qpos[:20]=p['right_path'][-1]
    d.qpos[20:42]=p['receiver'][0]
    mj.mj_forward(m,d)
    return m,d,ids,roll

if __name__=='__main__':
    np.savez(DIR/'plan.npz',**plan())
