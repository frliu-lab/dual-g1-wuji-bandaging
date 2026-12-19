"""Left index release candidates. Each 25 Hz difference is added to braid3's existing hand references before dynamic simulation."""
import numpy as np
from silk_peak import prepare,load,root,T,refit,fk,m,d,bare,CubicSpline

def evaluate(z,corr):
    g=bare.padids[1,1]
    s=CubicSpline(T,corr,bc_type='clamped')
    for start in (6.,10.):
        ix=np.arange(round((start+.2)*500),round((start+.92)*500))
        predicted=z['q'][ix]+s(ix/500)
        print('peak40',np.rad2deg(np.abs(np.diff(predicted[::20,41:45],axis=0))).max(axis=0))
        offsets=[]
        for j,qs in zip(ix[::2],predicted[::2]):
            fk(z,j,0.)
            v=d.geom_xpos[g].copy()
            d.qpos[bare.qidx]=qs
            bare.mj.mj_fwdPosition(m,d)
            offsets.append(np.linalg.norm(v-d.geom_xpos[g])*1000)
        offs=np.array(offsets)
        print('pad diff mm', round(offs[z['fn'][ix[::2],4]>.5].max(),5),round(offs.max(),3))
if __name__=='__main__':
    prepare()
    z=load('braid3')
    for i,(release,strength) in enumerate([(.49,1.55),(.445,2.25)]):
        dq=np.zeros((801,58))
        for start in (6.,10.):
            dq+=refit(z,True,start+.24,start+.88,start+release,strength=strength,index=True,steps=6)
        evaluate(z,dq)
        np.savez_compressed(root/f'poise_{i}.npz',t=T,dq=dq)

