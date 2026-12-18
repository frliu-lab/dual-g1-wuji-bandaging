import bare,manual_scene
from shear_contact import *
from manual_sim import *
model=manual_scene.build('bare',tools=True)
buf=mj.MjData(model)
def settools(m,d,tool):
    if tool[0]==0:C,R,a=tp.C0,tp.B0,jaw
    else:C,R,a=tool[:3],tool[3:12].reshape(3,3),tool[12]
    U=Rotation.from_rotvec([0,0,-a]).as_matrix()
    d.mocap_pos[2:4]=C
    d.mocap_quat[2:4]=np.roll(Rotation.from_matrix(np.stack((R,R@U))).as_quat(),1,axis=1)
    m.geom_pos[m.geom('grip1').id]=U.T@np.array([.063*np.cos(a)-.073*np.sin(a),-.079,0.])
    m.geom_quat[m.geom('grip1').id]=np.roll(Rotation.from_matrix(U.T@Rotation.from_rotvec([np.pi/2,0.,0.]).as_matrix()).as_quat(),1)
    return C,R,a
def scan(z,stride=5):
    pairs={}
    M,D=bare.m,bare.d
    m,d=model,buf
    bare.m,bare.d=m,d
    m.geom_size[m.geom('forearm').id,0]=.046
    try:
        for j in range(0,len(z['t']),stride):
            t=z['t'][j]
            settools(m,d,z['tool'][j])
            physical(z['q'][j],z['x'][j],z['axis'][j])
            for c in d.contact:
                if c.dist>=0:continue
                a,b=sorted(label(g) for g in c.geom)
                tool=lambda x:x.startswith(('edge','neck','grip'))
                if tool(a) and tool(b):continue
                if not (tool(a) or tool(b) or 'worktop' in [a,b]):continue
                if 'roll' in (a,b) and 'worktop' in (a,b):continue
                if 'grip' in a and any(s in b for s in ('right_index','right_middle','right_thumb')) and b.endswith(('cap','elastomer')):continue
                pairs[a,b]=max(pairs.get((a,b),(0,0)),(-c.dist*1e3,round(float(t),3)))
    finally:bare.m,bare.d=M,D
    return {str(k):v for k,v in pairs.items()}
if __name__=='__main__':
    print(scan(dict(np.load(work/(sys.argv[1]+'.npz')))))

