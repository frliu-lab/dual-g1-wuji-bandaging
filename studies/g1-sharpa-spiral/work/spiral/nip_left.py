"""Refit loaded Sharpa thumb seat and tip margin on two previously recorded
32 s traces. Generate nip_left.npz first, then use nip_left.py nip_left2
for the additional 8 s and 12.58 s turns. Append --check for offline checks.
 The offsets are a control reference, never a pose override.
This check holds the web and other hand fixed. A new rollout is required.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import json
import sys
import hashlib
from feed_away import geometry,linear,contacts,width,sl,T,m,d,bare,root,sample
from scipy.interpolate import CubicSpline
from scipy import sparse
import clarabel
import numpy as np
from seat_audit import Stock
from hand_tool import closest,cells,parts
from igl.copyleft import cgal
from hand_self import audit


def load(k):
    with np.load(root/(k+'.npz')) as z:
        return {name:z[name] for name in ('body_q','tool','q','x','axis','fn','rows','web','logkey','unilateral')}


@geometry()
def solve(z, seat=-.216, cloth=.045):
    ks=np.arange(153,170)
    js=np.unique(np.r_[np.arange(ks[0]*20-38,ks[-1]*20+39,4),np.arange(3160,3280,5)])
    n=len(ks)
    knots=sample(np.eye(len(T))[:,ks])
    b=CubicSpline(T,knots,bc_type='clamped')(js/500)
    b[np.abs(b)<1.e-12]=0.
    W=sparse.kron(b,sparse.eye(width),format='csr')
    v=np.zeros((n,width))
    first=np.diff(np.pad(np.eye(n),((2,2),(0,0))),axis=0)
    second=np.diff(first,axis=0)
    H=sparse.kron(np.eye(n)+3.*first.T@first+15.*second.T@second,
        np.diag(np.r_[np.full(4,12.),np.full(3,4.),np.ones(17)]**2),format='csc')
    lower=np.minimum(0.,bare.lo[sl]+.0004-z['q'][js,sl])
    upper=np.maximum(0.,bare.hi[sl]-.0004-z['q'][js,sl])
    window=(js>=3130)&(js<=3280)
    upper[window,8]=np.minimum(0.,seat-z['q'][js[window],37])
    fixed=sparse.vstack([W,-W],format='csc')
    rhs=np.r_[upper.ravel(),-lower.ravel()]
    opt=clarabel.DefaultSettings()
    opt.verbose=False
    opt.max_threads=1
    def mat(rows,ix):
        ii=np.arange(width)[None,:]+np.array(ix)[:,None]*width
        M=sparse.csr_matrix((np.ravel(rows),ii.ravel(),np.arange(len(rows)+1)*width),shape=(len(rows),len(js)*width))
        return M@W
    for it in range(5):
        grad=[]; r=[]; target=[];pad=[];pos=[];pt=[]
        for i,j in enumerate(js):
            u=b[i]@v
            near,delta=linear(z,j,u)
            for k,g in enumerate(bare.padids[1]):
                J=1000.*bare.pointjac(m.geom_bodyid[g],d.geom_xpos[g])[:,sl]
                w=14. if near[k] or j<=3230 else 1.
                pad.extend(J*w);pos.extend([i]*3)
                pt.extend((J@u-delta[k])*w)
            for pair,gap,G in contacts():
                if gap>1.2 or np.linalg.norm(G)<1.e-7:continue
                margin=min(.42,.91*max(.01,gap-G@u))
                grad.append(-G);r.append(i);target.append(gap-G@u-margin)
            if j==3215 and cloth:
                for name,body,_,p,normal,gap in closest(m,d,z['web'][j//5],z['rows'][j//5],z['logkey'][j,2],'left',30):
                    if name!='left_middle_DP_visual':continue
                    G=1000.*normal@bare.pointjac(body,p)[:,sl]
                    grad.append(-G);r.append(i);target.append(1000.*gap-G@u-cloth)
        A=mat(pad,pos); G=mat(grad,r)
        P=sparse.triu(H+A.T@A,format='csc')
        C=sparse.vstack([fixed,G],format='csc')
        h=np.r_[rhs,target]
        sol=clarabel.DefaultSolver(P,-A.T@np.array(pt),C,h,[clarabel.NonnegativeConeT(len(h))],opt).solve()
        if str(sol.status) not in ('Solved','AlmostSolved'):raise RuntimeError(sol.status)
        new=np.array(sol.x).reshape(n,width)
        print(it,np.max(abs(new-v)),sol.status,flush=True)
        if abs(new-v).max()<.00001:
            v=new;break
        v=new
    correction=np.zeros((801,58))
    correction[:,sl]=knots@v
    return correction


def crossings(z,j):
    """Check all left visual triangles for crossing the actual ribbon at j."""
    k=j//5
    F,_=cells(int(z["rows"][k]),int(z["logkey"][j,2]))
    X=z["web"][k,:1+int(z["rows"][k])].reshape(-1,3).astype(float)
    _,mesh=parts(m,'left')
    low,high=X.min(0),X.max(0)
    for g,(v,f,_,lo,hi) in mesh.items():
        p=d.geom_xpos[g]
        R=d.geom_xmat[g].reshape(3,3)
        if np.any((p+m.geom_rbound[g]<low)|(p-m.geom_rbound[g]>high)):
            continue
        local=(X-p)@R
        if np.any((local.min(0)>hi)|(local.max(0)<lo)):
            continue
        outside=np.hstack([local<lo,local>hi])
        ff=F[~np.all(outside[F],axis=1).any(1)]
        if len(ff) and len(cgal.intersect_other(v,f,local,ff,True,True)[0]):
            yield (m.geom(g).name,j/500.)


@geometry()
def inspect(z,correction,exact=False):
    js=np.arange(3010,3460)
    t=js/500
    full=CubicSpline(T,correction,bc_type="clamped")(t)
    pad=[];pairs={};cloth={};mc=[]
    x=Stock('left')
    mod=[];web_hits=[]
    for j,dq in zip(js,full):
        u=dq[sl]
        near,delta=linear(z,j,u)
        for k in np.flatnonzero(near | (z['fn'][j,3:]>.01)):
            pad.append(np.linalg.norm(delta[k]))
        for pair,gap,G in contacts():
            name=' '.join(pair)
            pairs[name]=min(pairs.get(name,(10.,0)),(gap,j/500))
        x.pose((z['q'][j]+dq)[36:])
        a=x.measure("thumb_MC",exact=exact)
        mc.append((a['peak_mm'],a.get('triangle_pairs',0),j/500))
        if j%5==0:
            mod.append(d.qpos.copy())
            if exact:web_hits.extend(crossings(z,j))
            if 3175<=j<=3275 or exact:
                for name,body,_,p,normal,gap in closest(m,d,z['web'][j//5],z['rows'][j//5],z['logkey'][j,2],'left',30):
                    cloth[name]=min(cloth.get(name,(10.,0.)),(1000.*gap,j/500))
    q=z['q'][js]+full
    result=dict(window=[6.02,6.918],loaded_tip_max_displacement_mm=float(max(pad)),minimum_rigid_gap_mm=min(p[0] for p in pairs.values()),
        rigid_gaps=pairs,thumb_peak_mm=max(mc)[0],thumb_triangle_pairs_500hz=sum(v[1] for v in mc) if exact else None,
        cloth_minimum_mm=cloth,joint_margin_rad=float(min(np.min(q-bare.lo),np.min(bare.hi-q))),
        max_delta_rad=abs(full).max(0).tolist())
    if exact:
        result["web_intersections_100hz"]=web_hits
        hand=audit({'body_q':np.array(mod)},stride=1,m=m)
        result['finger_palm_mm']=hand['finger_palm']['peak_mm']
        for k in ('opposite','interdigit'):result[k]=hand[k]
    print({k:v for k,v in result.items() if k not in ('max_delta_rad','rigid_gaps')},flush=True)
    return result


def distal(angle=.105, second=.055):
    """Project two thumb rotations into the rolling pad's local null space.

    The input and output are offsets relative to the same land2 trajectory.
    The initial directions follow feed_thumb.fit. A nonlinear position
    projection at every knot keeps the soft pad's centre fixed.
    """
    from feed_pose import window
    from feed_sim import m as model,d as buf,mj
    source=load('land2')['body_q'][::20]
    with np.load(root/'nip_left.npz') as base:
        assert np.array_equal(T,base['t'])
        result=base['dq'].copy()
    turn=(angle*window(T,7.55,7.94,8.16,8.66)
          +second*window(T,12.23,12.49,12.67,12.99))
    q=bare.qidx[36:41]
    dofs=model.jnt_dofadr[np.searchsorted(model.jnt_qposadr,q)]
    J=np.empty((3,model.nv))

    def centre():
        mj.mj_fwdPosition(model,buf)
        return buf.geom_xpos[bare.padids[1,0]].copy()

    for j in np.flatnonzero(turn):
        buf.qpos[:]=source[j]
        start=centre()
        direction=([.022,-.13,.55,.17,-1.] if T[j]<10. else [.36,-.30,.49,.66,-1.])
        buf.qpos[q]+=np.array(direction)*turn[j]
        for _ in range(7):
            p=centre()
            if np.linalg.norm(start-p)<1.e-10:break
            mj.mj_jac(model,buf,J,None,p,bare.bodies[1,0])
            buf.qpos[q]+=np.linalg.lstsq(J[:,dofs],start-p,rcond=1.e-8)[0]
        if np.linalg.norm(start-centre())>=1.e-7:
            raise RuntimeError(f'Thumb pad projection failed at knot {j}')
        result[j,36:41]+=buf.qpos[q]-source[j,q]
    return result


def inspect_distal(z,dq):
    """Check the three revised intervals on the 3 x 3 feed surface."""
    from nip_exact import Links,m as model,d as buf,mj
    from nip_surface import surface
    g=Links('left')
    ids=np.r_[602:692,750:870,1215:1310]
    spline=CubicSpline(T,dq,bc_type='clamped')
    z['refine']=3
    for i in ids:
        buf.qpos[:]=z['body_q'][5*i]
        buf.qpos[bare.qidx]+=spline(i/100)
        mj.mj_fwdPosition(model,buf)
        V,F=surface(z,i)
        g.check(int(i),V,F,V.min(0),V.max(0))
    hits={key:frames for key,frames in g.events.items() if frames}
    result=dict(refine=3,windows_100hz=[[602,691],[750,869],[1215,1309]],
                samples=len(ids),web_crossings_by_link=hits,narrow_phase_calls=g.narrow)
    x=Stock('left')
    js=np.r_[3750:4350,6075:6550]
    full=spline(js/500)
    peak=0.;minimum=np.inf;tip=0.
    with geometry():
        for j,u in zip(js,full):
            _,delta=linear(z,j,u[sl])
            tip=max(tip,np.linalg.norm(delta[0]))
            for pair,gap,_ in contacts():
                if 'left_thumb' in ' '.join(pair):minimum=min(minimum,gap)
            x.pose((z['q'][j]+u)[36:])
            peak=max(peak,x.measure('thumb_MC')['peak_mm'])
    result.update(distal_tip_max_mm=tip,distal_rigid_min_mm=minimum,
                  distal_thumb_peak_mm=peak)
    print(result,flush=True)
    return result


def main():
    prefix=sys.argv[1] if len(sys.argv)>1 else 'nip_left'
    if not (prefix.startswith('nip_left') and prefix.replace('_','').isalnum()):raise ValueError(prefix)
    z=load('land2Half')
    if '--check' in sys.argv:
        dq=np.load(root/(prefix+'.npz'))['dq']
    else:
        params=[float(x) for x in sys.argv[2:]]
        dq=distal(*params) if prefix.startswith('nip_left2') else solve(z,*params)
        print(abs(dq).max(0).round(5))
        np.savez_compressed(root/(prefix+'.npz'),dq=dq,t=T)
    results={}
    for key,item in [('land2Half',z),('land2',load('land2'))]:
        if prefix.startswith('nip_left2'):
            r=inspect_distal(item,dq)
        else:r=inspect(item,dq,'--check' in sys.argv)
        r['correction_sha256']=hashlib.sha256((root/(prefix+'.npz')).read_bytes()).hexdigest()
        r['sha256']=hashlib.sha256((root/(key+'.npz')).read_bytes()).hexdigest()
        results[key]=r
    (root/(prefix+('_mesh' if '--check' in sys.argv else '_fit')+'.json')).write_text(json.dumps(results,indent=2))
if __name__=='__main__':main()

