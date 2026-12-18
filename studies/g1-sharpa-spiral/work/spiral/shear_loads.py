"""Net wrench balance for a quasistatic pinch with inertial correction."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
def skew(x):
    a,b,c=x
    return np.array([[0,-c,b],[c,0,-a],[-b,a,0]])
def loads(z,mass=.038,mu=.78):
    ids=np.flatnonzero(z['tool'][:,13]>0)
    v=z['tool'][ids]
    mat=v[:,3:12].reshape(-1,3,3)
    # Lightweight scissors with elastomer handles and spring preload.
    com=np.array([.045,-.028,0.])
    x=v[:,:3]+mat@com
    dt=.002
    diff=lambda data:np.gradient(data,dt,axis=0)
    acc=diff(diff(gaussian_filter1d(x,6,axis=0,mode='nearest')))
    rot=np.einsum('nji,njk->nik',mat,diff(gaussian_filter1d(mat,6,axis=0,mode='nearest')))
    w=rot[:,[2,0,1],[1,2,0]]
    I=np.array([.000165,.000043,.00019])*mass/.038
    mom=diff(w)*I+np.cross(w,w*I)
    fn=[];ratio=[];res=[];forces=[]
    for k,(R,angle) in enumerate(zip(mat,v[:,12])):
        # Three grip contacts, local X normal. Fixed handle + two sliding saddle contacts.
        at=.063*np.cos(angle)-.073*np.sin(angle)-.0055
        pts=np.array([[.0915,-.079,0],[at,-.067,0],[at,-.091,0]])
        J=np.vstack((np.tile(np.eye(3),(1,3)),np.hstack([skew(p-com) for p in pts])))
        # Spring closing effort plus a small cutting resistance while shearing.
        effort=5.1+1.1*(1-angle/.205)+.45*(z['start_cut']<=z['t'][ids[k]]<=z['cut_time'])
        B=np.vstack((J,np.array([-1,0,0,0,0,0,0,0,0])))
        demand=np.r_[mass*R.T@(acc[k]+[0,0,9.81]),mom[k],effort]
        f=np.linalg.lstsq(B,demand,rcond=None)[0]
        res.append(abs(B@f-demand).max())
        f=f.reshape(3,3)
        forces.append(f)
        n=f[:,0]*[-1,1,1];fn.append(n)
        ratio.append(np.linalg.norm(f[:,1:],axis=1)/(n*mu))
    return dict(min_normal_N=float(np.min(fn)),max_normal_N=float(np.max(fn)),
        peak_friction_usage=float(np.max(ratio)),max_residual=float(np.max(res)),assumed_mass_kg=mass,assumed_mu=mu),ids,np.array(forces)
if __name__=='__main__':
    import sys
    from manual_plan import work
    print(loads(dict(np.load(work/(sys.argv[1]+'.npz'))))[0])

