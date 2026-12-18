"""Finite-cylinder check over every deployed triangle near the peel boundary.

The closest projected point lies inside a face on the axis, on one of
three edges in the axial interval, or on one of the two cap sections.
The sheet midsurface uses the viewer's exact diagonals. No tolerance for
unknown compliance is inferred from this geometric diagnostic.
"""
import numpy as np
import sys

def dot(x,y):
    return np.sum(x*y,axis=-1)

def radius(tri,h=.059):
    """Return minimum radial distance for triangles in local xyz, axis z."""
    x,y,z=tri.transpose(2,0,1)
    ax,ay,az=(a[:,0] for a in (x,y,z))
    u,v=x[:,1]-ax,y[:,1]-ay
    s,t=x[:,2]-ax,y[:,2]-ay
    det=u*t-v*s
    nz=abs(det)>1.e-20
    a=(ay*s-ax*t)/np.where(nz,det,1.)
    b=(ax*v-ay*u)/np.where(nz,det,1.)
    face=nz&(a>=0)&(b>=0)&(a+b<=1)&(abs(az+a*(z[:,1]-az)+b*(z[:,2]-az))<=h)
    start=tri[:,:,:2]
    delta=np.roll(start,-1,axis=1)-start
    dz=np.roll(z,-1,axis=1)-z
    dz_safe=np.where(dz==0,1.,dz)
    lo=(-h-z)/dz_safe
    hi=(h-z)/dz_safe
    begin=np.maximum(0.,np.where(dz==0,0.,np.minimum(lo,hi)))
    end=np.minimum(1.,np.where(dz==0,1.,np.maximum(lo,hi)))
    def nearest(p,d,l,r):
        q=p+d*np.clip(-dot(p,d)/np.maximum(dot(d,d),1e-24),l,r)[...,None]
        return dot(q,q)
    good=(begin<=end)&((dz!=0)|(abs(z)<=h))
    r2=np.where(good,nearest(start,delta,begin,end),np.inf).min(axis=1)
    for cut in [lo,hi]:
        hit=(cut>=0)&(cut<=1)&(dz!=0)
        q=start+delta*cut[...,None]
        dr=nearest(q,np.roll(q,-1,axis=1)-q,0.,1.)
        r2=np.minimum(r2,np.where(hit&np.roll(hit,-1,axis=1),dr,np.inf).min(axis=1))
    return np.where(face,0.,np.sqrt(r2))

def measure(web,x,axis,rows):
    stop=min(len(web),1356)
    if stop<=560:raise ValueError('no winding states')
    frames=np.arange(560,stop)
    a=axis[frames]
    u=np.cross(a,np.eye(3)[np.argmin(abs(a),axis=1)])
    u/=np.linalg.norm(u,axis=1,keepdims=True)
    basis=np.stack((u,np.cross(a,u),a),axis=-1)
    assert np.max(abs(np.linalg.norm(a,axis=1)-1.))<1.e-6
    i,j=np.where(np.arange(1,13)[None,:]<=rows[frames,None])
    bands=rows[frames[i]]-j-1
    p=web[frames[i,None],bands[:,None]+np.arange(2)].reshape(-1,22,3)
    local=(p-x[frames[i],None])@basis[i]
    cells=(np.arange(10)[:,None]+np.array([0,11,1,1,11,12])).reshape(20,3)
    rr=radius(local[:,cells].reshape(-1,3,3)).reshape(-1,20)
    mm=1000*np.maximum(0.,.027-rr)
    worst,cell=np.unravel_index(mm.argmax(),mm.shape)
    peak=np.zeros(len(frames))
    np.maximum.at(peak,i,mm.max(axis=1))
    return dict(samples=len(frames),hz=100,rows_examined=12,
        max_mm=float(mm[worst,cell]),elapsed_s=float(frames[i[worst]]*.01),
        row_from_peel=int(j[worst]+1),column=int(cell//2),
        over_1mm=int((peak>1.).sum()),over_0p01mm=int((peak>.01).sum()))

def test():
    triangles=np.array([
      [[1,0,0],[0,1,0],[1,1,0]], [[-2,-1,0],[2,-1,0],[0,1,0]],
      [[2,-1,0],[2,1,0],[0,0,2]], [[2,-1,0],[2,1,0],[0,0,-2]],
      [[2,-1,2],[2,1,2],[0,0,2]], [[2,0,0],[3,0,0],[4,0,0]],
      [[-2,-1,0],[2,-1,0],[0,1,4]]],float)
    truth=[np.sqrt(.5),0,1,1,np.inf,2,.5]
    for order in ([0,1,2],[2,1,0],[1,2,0]):
        np.testing.assert_allclose(radius(triangles[:,order],1.),truth,atol=1e-10)
if __name__=='__main__':
    from pathlib import Path
    test()
    for key in sys.argv[1:]:
        with np.load(Path(__file__).resolve().parents[2]/'outputs/video_retarget/feed'/(key+'.npz')) as z:
            print(key,measure(z['web'],z['x'][::5],z['axis'][::5],z['rows']))

