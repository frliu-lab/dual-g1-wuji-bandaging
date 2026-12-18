"""Fit eased, task-dependent Sharpa preshapes with constrained contact IK.
Reference changes only. No positions in the dynamic replay are overwritten."""
from wbc_sim import *
from wbc_collision import model,buf,settools
import bare,hand_shell,hand_tool
from scipy.ndimage import gaussian_filter1d
from pathlib import Path
D=out/'dex'
D.mkdir(exist_ok=True)
m,d=bare.m,bare.d=model,buf
m.geom_margin[:]=.0028
t=np.arange(801)*.04
st=np.arange(801)*20
def gate(a,b,c=40,e=42):
    return smooth5((t-a)/(b-a))*smooth5((e-t)/(e-c))
def preshape(Q):
    target=Q.copy()
    # Opposition, flexion cascade and mild abduction. Release at the MCP
    # leads relaxation of the distal chain, with ulnar digits trailing.
    rest=np.array([47,-8,21,-2,17,18,-3,23,13,22,0,28,16,25,3,32,18,5,29,6,36,21])
    openp=np.array([56,-12,26,-6,20,11,-5,15,10,14,-2,19,12,17,3,24,14,3,22,6,28,18])
    for off in (7,36):
        dest=target[:,off:off+22]
        right=off==7
        stages=([(0.,.2,2.,4.8,rest), (1.6,3.5,4.4,5.84,openp),
                 (8.35,8.93,9.04,9.8,rest),(12.44,13.51,14.3,16.5,rest),
                 (14.1,15.41,15.54,16.91,openp),(24.23,24.85,25.12,26.05,openp),
                 (28.48,29.82,30.03,31.3,openp),(29.,30.88,40.,41.,rest)]
                if right else [(-1,-.3,.01,1.15,rest),(.05,.55,.68,1.39,openp),
                 (6.68,7.15,7.18,7.77,openp),(10.65,11.11,11.18,11.8,openp),
                 (24.47,25.61,25.83,27.39,openp),(25.31,27.53,40,41,rest)])
        delays=np.array([0,.01,.035,.02,.075,0,0,.04,.075,.01,.01,.06,.08,.02,.02,.08,.105,.03,.045,.04,.09,.12])
        for a,b,c,e,p in stages:
            u=t[:,None]-delays
            if a==0:a=-1;b=-.3
            W=smooth5((u-a)/(b-a))*smooth5((e-u)/(e-c))
            dest+=W*(np.deg2rad(p)-dest)
        # Ulnar support fingers follow grasp closure without trying to touch the tool.
        if right:
            w=gate(14.5,16.9,24.1,25.1)
            curl=.46*gate(16.15,17.62,23.51,24.49)+.54*gate(18.1,20.4,20.87,22.97)
            v=np.array([18,4,25,15,4,24,6,30,18])+curl[:,None]*[15,0,17,8,3,14,0,17,8]
            dest[:,13:]+=w[:,None]*(np.deg2rad(v)-dest[:,13:])
            w=gate(24.65,25.95,28.58,29.72)
            curl=gate(25.48,26.95,27.94,29.48)
            # Keep the thumb base outside the palm shell. Fold the other
            # fingers progressively as the thumb extends for the final press.
            v=np.array([83,6,42,-10,20,11,-6,25,15,16,-2,29,17,21,3,34,19,6,26,6,39,23])
            v=v+curl[:,None]*[12,4,-15,-3,-9,5,0,6,4,6,0,8,6,9,0,8,4,1,9,0,6,5]
            dest+=w[:,None]*(np.deg2rad(v)-dest)
        else:
            w=gate(.15,1.58,5.05,6.24)+gate(12.57,13.95,24.07,25.21)
            curl=gate(1.03,2.09,3.51,5.72)+.63*gate(13.5,15.88,20.61,22.95)+.37*gate(18.4,20.45,21.21,23.86)
            v=np.array([12,5,29,19,4,24,7,39,21])+curl[:,None]*[7,1,10,5,2,10,2,9,5]
            dest[:,13:]+=w[:,None]*(np.deg2rad(v)-dest[:,13:])
        # Encourage distal / middle flexion coupling in the transfer windows.
        w=gate(5.,5.92,12.44,13.54)[:,None]
        dest[:,13:]+=w*.45*(np.deg2rad(rest[13:])-dest[:,13:])
    return target
def prep():
    z=dict(np.load(work/'main.npz'))
    Q=z['q'][st]
    target=preshape(Q)
    return z,Q,target
def fit(z,Q,goal,side,idx,iters=8,detail=False,arc=False):
    off=29*side
    var=np.arange(off,off+29)
    n=len(idx);nv=len(var);N=n*nv
    ref=Q[idx][:,var].copy();q=ref.copy()
    want=goal[idx][:,var].copy()
    free=(1-gate(4.64,5.83,8.33,9.14)-gate(9.22,9.84,12.47,13.45)-gate(15.63,16.96,24.27,24.89)
           if not side else 1-gate(.66,1.34,6.66,7.1)-gate(7.28,7.8,10.66,11.12)-gate(11.27,11.82,24.5,25.46))
    # Preserve tripod through contact and reclose. Leave ulnar fingers independent.
    grip=(gate(5.54,5.81,8.43,8.78)+gate(9.45,9.84,12.5,12.88)+gate(16.54,17.02,24.31,24.66)
            if not side else gate(.98,1.35,6.64,7.05)+gate(7.33,7.79,10.66,11.05)+gate(11.27,11.81,24.49,24.99))
    press=gate(25.18,25.96,28.67,29.59) if not side else 0*t
    weight=np.ones_like(want)
    weight[:,:7]=26.
    if arc:
        u=gate(24.96,25.64,28.76,29.56)[idx]
        weight[:,:7]-=u[:,None]*21.
        weight[:,[20,25,27]]+=u[:,None]*9
        weight[:,[12,16]]+=u[:,None]*.5
    A=gate(14.9,16.05,16.65,17.025)+gate(24.34,25.81,28.72,30.02) if not side else 0*t
    span=np.ones_like(want)*1.45
    span[:,:7]=A[idx,None]*.38
    if arc:span[:,:7]*=1.+.75*u[:,None]
    span[:,7:20]*=(1-grip[idx,None])
    span[:,7:20]*=np.clip(.2+free[idx,None]*2,0,1)
    lower=np.maximum(lo[var]+.002-ref,-span)
    upper=np.minimum(hi[var]-.002-ref,span)
    if arc:
        for k,bound in [(25,68),(20,58)]:
            upper[:,k]=np.minimum(upper[:,k],np.deg2rad(90-(90-bound)*u)-ref[:,k])
    lower=np.minimum(0,lower);upper=upper if arc else np.maximum(0,upper)
    upper[:,7]=np.minimum(upper[:,7],np.maximum(1.69,ref[:,7]*(1-press[idx]))-ref[:,7])
    upper[:,8]=np.minimum(upper[:,8],np.maximum(.198,ref[:,8]*(1-press[idx]))-ref[:,8])
    lower[:,21]=np.maximum(lower[:,21],np.minimum(-.061,ref[:,21]*(1-press[idx]))-ref[:,21])
    if side:
        upper[:,7:9]=np.maximum(upper[:,7:9],0)
    upper=np.maximum(upper,lower)
    D1=sp.diags([-np.ones(n-1),np.ones(n-1)],[0,1],shape=(n-1,n))
    D2=sp.diags([np.ones(n-2),-2*np.ones(n-2),np.ones(n-2)],[0,1,2],shape=(n-2,n))
    R=sp.kron(2.*(D1.T@D1)+190.*(D2.T@D2),sp.diags(([2.]*7 if arc else [24.]*7)+[1.]*22),format='csc')
    # Smooth absolute ulnar motion, not the natural turn of the contacting digits.
    prior=ref.copy()
    prior[:,20:]=0
    linear=(weight*(ref-want)).ravel()+R@(ref-prior).ravel()
    H=sp.diags(weight.ravel())+R
    opt=clarabel.DefaultSettings();opt.verbose=False;opt.max_iter=65;opt.tol_gap_rel=2e-6;opt.tol_feas=1.e-7
    x=np.zeros_like(ref);fixed=np.full((n,3),np.nan)
    if arc:x=np.load(D/'second.npz')['dq'][idx][:,var].copy()
    for it in range(iters):
        rows=[];bounds=[];ids=[];err=[];cost=[];knot=[];res=[]
        for k,i in enumerate(idx):
            j=st[i]
            d.qpos[:]=z['body_q'][j]
            X,B=z['x'][j],z['axis'][j]
            settools(m,d,z['tool'][j])
            m.geom_size[arm,0]=.046 if t[i]>24.8 else .049
            y=Q[i].copy();y[var]+=x[k]
            physical(y,X,B)
            def add(a,gap,goal):
                if np.linalg.norm(a[span[k]>1e-6])<1.e-7:return
                rows.append(-a);bounds.append(gap-goal-a@x[k]);ids.append(k)
            for c in d.contact:
                if not check(c) or c.dist>.0027:continue
                g,h=c.geom
                b,u=m.geom_bodyid[[g,h]]
                if not (61-30*side<=b<=90-30*side or 61-30*side<=u<=90-30*side):continue
                if (g in caps[0] or h in caps[0]) and (label(g).startswith('grip') or label(h).startswith('grip')):continue
                a=c.frame[:3]@(pointjac(u,c.pos)-pointjac(b,c.pos))[:,var]
                add(a,c.dist,.00048 if b in active and u in active else .0007)
            if side==0 and (15<t[i]<17.11 or (24.33 if detail else 24.7)<t[i]<29.9):
                for name,b,kind,p,normal,gap in hand_shell.closest(m,d,X,B,(.035 if t[i]>25. else .004) if detail else .0028):
                    if b<61:continue
                    if not detail:
                        add(normal@pointjac(b,p)[:,var],gap,.0018 if kind=='forearm' and name=='right_thumb_DP' else .00095)
                        continue
                    clearance=.0013
                    if kind=='forearm' and t[i]>25.:
                        if name.startswith('right_thumb'):clearance=.0020 if name=='right_thumb_DP' else .00145
                        else:
                            w=smooth5((t[i]-25.1)/.7)*smooth5((27.24-t[i])/.62)
                            clearance=.006+(.013 if arc else .017)*w
                    if gap<clearance+.004:add(normal@pointjac(b,p)[:,var],gap,clearance)
                if detail and 25.3<t[i]<28.9:
                    for name,b,kind,p,normal,gap in hand_tool.closest(m,d,z['web'][j//5],z['rows'][j//5],z['logkey'][j,2],grid=4):
                        add(normal@pointjac(b,p)[:,var],gap,.00055)
                if press[i]>.01:
                    p=tips()[0,0]
                    if it==0:
                        if arc:
                            physical(Q[i],X,B)
                            fixed[k]=tips()[0,0].copy()
                            physical(y,X,B)
                        else:fixed[k]=p.copy()
                    a=pointjac(bodies[0,0],p)[:,var]
                    cost.extend(a);knot.extend([k]*3)
                    err.extend(a@x[k]+fixed[k]-p)
                    res.append(np.linalg.norm(fixed[k]-p)*1e3)
        def assemble(a,k):
            return sp.csr_matrix((np.ravel(a),np.ravel(np.array(k,dtype=int)[:,None]*nv+np.arange(nv)),np.arange(len(a)+1)*nv),shape=(len(a),N)).tocsc()
        C=assemble(rows,ids)*100
        # Quadratic one-sided safety costs avoid infeasible QPs near a fixed contact.
        E=assemble(cost,knot)
        gain=2e6 if it<4 else 1.e8
        hc=H+gain*(E.T@E)
        gc=linear-gain*(E.T@np.array(err))
        L=len(rows);I=sp.eye(N);S=sp.eye(L)
        G=sp.bmat([[I,None],[-I,None],[C,-S]],format='csc')
        if arc:
            h=np.r_[np.minimum(np.maximum(x,upper),x+.065).ravel(),-np.maximum(np.minimum(x,lower),x-.065).ravel(),100*np.array(bounds)]
        else:h=np.r_[np.maximum(lower,np.minimum(upper,x+.29)).ravel(),-np.minimum(upper,np.maximum(lower,x-.29)).ravel(),100*np.array(bounds)]
        P=sp.block_diag((hc,400*S),format='csc')
        r=clarabel.DefaultSolver(sp.triu(P,format='csc'),np.r_[gc,np.zeros(L)],G,h,[clarabel.NonnegativeConeT(len(h))],opt).solve()
        if str(r.status) not in ('Solved','AlmostSolved'):
            raise RuntimeError(f'hand {side} iteration {it}: {r.status}')
        nx=np.asarray(r.x[:N]).reshape(x.shape)
        step=nx-x
        x+=step*((.63 if it<10 else .78) if arc else (.78 if it<4 else .96))
        print(side,idx[0],it,r.status,round(abs(step).max(),4),round(max(res,default=0.),4),round(max(r.x[N:],default=0)*10,3),flush=True)
    if not np.isfinite(x).all() or max(res,default=0.)>.25:
        raise RuntimeError('Invalid reference fit or excessive thumb displacement')
    Q[np.ix_(idx,var)]+=x
def run():
    z,Q,goal=prep()
    if '--update' not in sys.argv:
        for side in [0,1]:
            fit(z,Q,goal,side,np.arange(801),10 if not side else 7)
        np.savez(D/'first.npz',t=t,dq=Q-z['q'][st],q=Q)
    Q[:]=np.load(D/'first.npz')['q']
    Q[595:765,:29]=z['q'][st[595:765],:29]
    fit(z,Q,goal,0,np.arange(595,765),14,detail=True)
    np.savez(D/'second.npz',t=t,dq=Q-z['q'][st],q=Q)
if __name__=='__main__':run()

