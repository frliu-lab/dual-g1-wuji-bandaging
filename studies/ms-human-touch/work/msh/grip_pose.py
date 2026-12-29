from pathlib import Path
import numpy as np
import mujoco as mj
from scipy.optimize import least_squares
HOME=Path(__file__).resolve().parents[2]
ROOT=HOME/'work'/'MS-Human-700'
SOURCE=ROOT/'MS-Human-700-Manipulation.xml'
OUT=HOME/'outputs'/'msh'
OUT.mkdir(exist_ok=True,parents=True)
GEOMS=['firstmc_skin_1_r','proximal_thumb_skin_r','distal_thumb_skin_r']+[
    f'{i}{n}_skin_r' for i in range(2,6) for n in ('proxph','midph','distph')]

def palm(data,name='capitate'):
    return data.body(name).xpos.copy(),data.body(name).xmat.reshape(3,3).copy()

def axis_dist(m,d,idx,center,axis):
    v=d.geom_xmat[idx].reshape(-1,3,3)[:,:,2]*m.geom_size[idx,1,None]
    p=d.geom_xpos[idx]-center
    v-=np.outer(v@axis,axis)
    p-=np.outer(p@axis,axis)
    s=np.clip(-np.sum(p*v,axis=1)/np.maximum(np.sum(v*v,axis=1),1.e-16),-1,1)
    return np.linalg.norm(p+s[:,None]*v,axis=1)-m.geom_size[idx,0]

def stock():
    m=mj.MjModel.from_xml_path(str(SOURCE))
    d=mj.MjData(m)
    mj.mj_resetDataKeyframe(m,d,0)
    mj.mj_forward(m,d)
    return m,d

def plan(center_local,radius=.024,verbose=False):
    m,d=stock()
    ids=np.array([m.geom(g).id for g in GEOMS])
    palm0,B=palm(d)
    ctr=palm0+B@np.array(center_local)
    active=np.delete(np.arange(20,42),17)
    def gap(x):
        d.qpos[active]=x
        d.qpos[37]=2.72*d.qpos[32]
        mj.mj_fwdPosition(m,d)
        return (axis_dist(m,d,ids,ctr,B[:,0])-radius)*1000
    init=d.qpos[active].copy()
    lo,hi=m.jnt_range[active].T
    out=[]
    for closing in [False,True]:
        guide=init.copy()
        guide[:4]=[.08,.390,.08,.08] if not closing else [.15,.365,.32,.21]
        guide[4:]=[.10,.22,.31,.19,0,.28,.31,.19,.022,-.04,.24,.31,.19,-.07,.23,.34,.19]
        if closing:
            guide[[5,9,14,18]]+=[.29,.29,.29,.03]
            guide[[6,10,15,19]]+=[.46,.46,.46,.23]
            guide[[7,11,16,20]]+=.28
        def cost(x):
            g=gap(x).reshape(5,3)
            return np.r_[g[:,2]-(0. if closing else 13.),np.minimum(g[:,:2]-(1.6 if closing else 6.),0.).ravel()*2.,
                         (x-guide)*np.array([4,3,3,2]+[8,3,3,3]*2+[13]+[8,3,3,3]*2)]
        result=least_squares(cost,guide,bounds=(lo+.006,hi-.006),max_nfev=45,ftol=2.e-5)
        g=gap(result.x)
        if verbose:print('close',closing,'q',d.qpos[20:42], 'gaps mm',g.reshape(5,3),'self',[(c.geom.tolist(),c.dist) for c in d.contact if c.geom.max()<300])
        out.append(d.qpos[20:42].copy())
    return np.array(out),ctr,B

if __name__=='__main__':
    plan([0,-.086,-.046],.024,True)
