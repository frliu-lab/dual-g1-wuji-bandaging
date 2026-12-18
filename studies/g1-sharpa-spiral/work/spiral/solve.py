import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from scene import *
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
import json

# Manual phase landmarks in the source, with the hidden return interpolated.
frames=np.array([0,8,16,24,33,42,50,58,68,77,85,92,100,108,116,125,134,142,151,159,168,176,184,192,199])
angles=[-130,-91,-49,-20,7,40,84,122,145,168,191,215,239,267,300,338,369,407,450,491,518,541,562,586,615]
phase=gaussian_filter1d(PchipInterpolator(frames,np.deg2rad(angles))(np.arange(200)),1.4)
t=np.arange(200)/25
# The gloved hand on screen left is the demonstrator's right.
raw=np.load(out/'detected.npy') if (out/'detected.npy').exists() else None
def hand_motion(i):
    # Anchor the two crossings manually, then use measured palm tracks to
    # modulate the free wrist's height and measured digit flexion.
    returns=np.array([0,5,15,19,32,49,60,65,68,82,102,114,120,133,145,153,158,161,175,199])
    right=[0,.1,1,1,1,1,1,1,1,0,0,1,1,1,1,1,1,1,0,0]
    left=[1,1,1,1,0,0,.7,1,1,1,1,1,1,0,0,.72,1,1,1,1]
    w=PchipInterpolator(returns,[right,left][i])(np.arange(200))
    if raw is None:
        return w,np.tile([535,245,.4] if i==0 else [795,507,.4],(200,1)),np.zeros(200,dtype=bool)
    target=np.array([[525,245],[800,490]][i])
    pts=np.full((200,3),np.nan)
    for k,track in enumerate(raw):
        valid=track[np.isfinite(track[:,0,0])]
        if len(valid)==0:continue
        p=min(valid,key=lambda x:np.linalg.norm(x[9,:2]-target))
        if np.linalg.norm(p[9,:2]-target)>210 or (p[9,0]<685)!= (i==0):continue
        u=p[6]-p[5];v=p[7]-p[6]
        pts[k]=[*p[9,:2],np.arccos(np.clip((u@v)/np.linalg.norm(u)/np.linalg.norm(v),-1,1))]
    ok=np.isfinite(pts[:,0])
    vals=np.array([np.interp(np.arange(200),np.where(ok)[0],col[ok]) for col in pts.T]).T
    return w,gaussian_filter1d(vals,3,axis=0),ok
tracks=[hand_motion(i) for i in range(2)]
def free_path(i):
    # Unwind on the same side, avoiding a chord across the forearm.
    a=phase.copy()
    if i==0:
        a[:15]=np.deg2rad(PchipInterpolator([0,5,11,15],[2,-18,-46,np.rad2deg(phase[15])])(np.arange(15)))
        for start,mid,end in [(68,93,114),(161,187,210)]:
            grid=[start,start+5,mid,end-5,end]
            offset=0 if start==80 else 360
            angles=[np.rad2deg(phase[start]),offset+126,offset+45,offset-41,offset-54]
            a[start:min(end,200)]=np.deg2rad(PchipInterpolator(grid,angles)(np.arange(start,min(end,200))))
    else:
        for start,mid,end in [(19,47,65),(120,146,158)]:
            offset=0 if start==19 else 360
            grid=[start,start+8,mid,end-8,end]
            angles=[np.rad2deg(phase[start]),offset-65,offset-151,offset-217,np.rad2deg(phase[end])-360]
            a[start:end]=np.deg2rad(PchipInterpolator(grid,angles)(np.arange(start,end)))
    return a
paths=[free_path(i) for i in range(2)]
def reference(k):
    theta=phase[k]
    coord=.035-.031*(theta-phase[0])/(2*np.pi)
    reel=center+coord*axis+orbit*radial(theta)
    goals=[]
    for i,sign in enumerate((-1,1)):
        w,measured,_=tracks[i]
        grip=w[k]
        depth=(.043 if i==0 else .009)+.00009*([245,507][i]-measured[k,1])
        reach=.055+.00012*sign*(measured[k,0]-[535,795][i])
        target=center+(orbit+depth*(1-grip))*radial(paths[i][k])+axis*(coord+sign*(.025+reach*(1-grip)))
        curl=np.clip(measured[k,2],.15,1.45)
        open_hand=np.array([.74,.09,.18,0,.24]+[.21,0,.17+.3*curl,.20]*3+[.07,.36,0,.53,.25])
        closed=np.array([1.18,-.08,.28,0,.5]+[.36,0,.82,.62]*3+[.1,.54,0,.85,.5])
        goals.append((target,grip,open_hand+grip*(closed-open_hand)))
    return reel,goals

m=build()
m.geom_margin[:]=.0013
d=mj.MjData(m)
roll=m.geom('roll').id
arm=m.geom('forearm').id
palm=[m.body(s+'_hand_C_MC').id for s in sides]
tip=[[m.geom(s+'_'+f+'_elastomer').id for f in ('thumb','index','middle')] for s in sides]
starts=[m.joint(s+'_shoulder_pitch_joint').qposadr[0] for s in sides]
qidx=np.r_[tuple(np.arange(j,j+29) for j in starts)]
v=qidx-1
lo,hi=m.jnt_range[m.dof_jntid[v]].T
active=set()
for b in range(m.nbody):
    if any(m.body(b).name.startswith(s+'_shoulder') or m.body_parentid[b] in active for s in sides):active.add(b)
def update(q,pos):
    d.qpos[qidx]=q
    d.mocap_pos[0]=pos
    rel=pos-center
    p=np.arctan2(front@rel,up@rel)-np.arccos((.047+roll_radius)/orbit)
    a=center+axis*(axis@rel)+radial(p)*.047
    b=pos-radial(p)*roll_radius
    d.mocap_pos[1]=(a+b)/2
    tangent=(b-a)/np.linalg.norm(b-a)
    d.mocap_quat[1]=np.roll(Rotation.from_matrix(np.column_stack([axis,tangent,np.cross(axis,tangent)])).as_quat(),1)
    mj.mj_fwdPosition(m,d)
def jac(body,p):
    jp=np.empty((3,m.nv))
    mj.mj_jac(m,d,jp,None,p,body)
    return jp[:,v]
def collision(c):
    a,b=m.geom_bodyid[c.geom]
    return (a in active or b in active)
def contacts():
    return [(m.geom(g).name or m.body(m.geom_bodyid[g]).name,m.geom(h).name or m.body(m.geom_bodyid[h]).name,round(-1000*c.dist,2)) for c in d.contact if collision(c) and c.dist<-.00001 for g,h in [c.geom]]
def seed(goals):
    return np.concatenate([np.r_[[-.28,sign*.33,-sign*.1,.20,-1.23,0,-sign*.25],goal[2]] for goal,sign in zip(goals,[-1,1])])
def solve(k,initial=None,weight=.01,iters=25):
    pos,goals=reference(k)
    default=seed(goals)
    if initial is None:initial=default.copy()
    q=initial.copy()
    for it in range(iters):
        update(q,pos)
        rows=[];res=[]
        def add(row,error,w):
            rows.append(np.atleast_2d(row)*w)
            res.append(np.atleast_1d(error)*w)
        for i,sign in enumerate([-1,1]):
            goal,grip,posture=goals[i]
            R=d.xmat[palm[i]].reshape(3,3)
            point=d.xpos[palm[i]]+R@np.array([.054,-sign*.018,.126])
            add(jac(palm[i],point),goal-point,.97)
            # Track the observed two-sided hand approach. Keep the spare fingers clear.
            for f,g in enumerate(tip[i]):
                here=d.geom_xpos[g]
                move=front*(1 if f>0 else -1)
                toward=goal+move*(.037+.018*(1-grip))+axis*(-.012 if f==2 else .004)
                toward+=up*sign*.007
                add(jac(m.geom_bodyid[g],here),toward-here,.14+grip*.26)
                if grip>.1:
                    points=np.zeros(6)
                    gap=mj.mj_geomDistance(m,d,g,roll,.25,points)
                    if 1e-9<abs(gap)<.25:
                        normal=(points[:3]-points[3:])/gap
                        J=normal@jac(m.geom_bodyid[g],points[:3])
                        add(J,.0003+.043*(1-grip)-gap,grip**2*(2. if f<2 else .75))
        for c in d.contact:
            if not collision(c) or c.dist>.00035:continue
            a,b=m.geom_bodyid[c.geom]
            n=c.frame[:3]
            add(n@(jac(b,c.pos)-jac(a,c.pos)),.00045-c.dist,4.5)
        J=np.vstack(rows)
        err=np.concatenate(res)
        reg=np.tile(np.r_[np.full(7,.011),np.full(22,.008)],2)
        H=J.T@J+np.diag(reg**2+weight**2+.00003)
        b=J.T@err+reg**2*(default-q)+weight**2*(initial-q)
        dq=np.linalg.solve(H,b)
        for _ in range(3):
            fixed=(q+dq<lo)|(q+dq>hi)
            if not fixed.any():break
            dq[fixed]=np.clip(q+dq,lo,hi)[fixed]-q[fixed]
            dq[~fixed]=np.linalg.solve(H[~fixed][:,~fixed],(b-H[:,fixed]@dq[fixed])[~fixed])
        q=np.clip(q+min(.68,.18/max(1e-8,np.max(abs(dq))))*dq,lo,hi)
    return q
def run():
    if raw is None: raise FileNotFoundError("Run track.py before fitting.")
    qs=[]
    for k in range(200):
        q=solve(k,qs[-1] if qs else None,.018 if qs else .002,15 if qs else 80)
        qs.append(q)
    for _ in range(2):
        guide=gaussian_filter1d(qs,2,axis=0)
        qs=np.array([solve(k,x,.025,9) for k,x in enumerate(guide)])
    np.savez(out/'solution.npz',q=qs,phase=phase,reel=[reference(k)[0] for k in range(200)],confidence=[s[2] for s in tracks],grip=[s[0] for s in tracks],names=[m.joint(j).name for j in m.dof_jntid[v]])
def evaluate():
    qs=np.load(out/'solution.npz')['q']
    stats=[]
    for k,q in enumerate(qs):
        pos,goals=reference(k)
        update(q,pos)
        gaps=[np.round([1000*mj.mj_geomDistance(m,d,g,roll,.25,None) for g in group],1).tolist() for group in tip]
        bad=contacts()
        largest=max(bad,key=lambda x:x[-1]) if bad else None
        if k%20==0:print(k,gaps,largest)
        stats.append((len(bad),0 if not bad else largest[-1],gaps))
    print('colliding frames',sum(x[0]>0 for x in stats),'worst',max(x[1] for x in stats),'speed',abs(np.diff(qs,axis=0)).max()*25)
if __name__=='__main__':
    run()
    evaluate()

