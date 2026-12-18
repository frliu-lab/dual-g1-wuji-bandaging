import bare
from press_key import *
import complete_scene
blocks=complete_scene.build('bare',tools=True)
buf=mj.MjData(blocks)
G=np.column_stack([Fend[0],Fend[1],-Fend[2]])
def parts(log):
    force,h,load,b,u=log
    return np.array([key+[u+.003,0,0],[h+.006,-.013,-.004],[h+.004,-.013,-.004+.0148*smooth((.059-h)/.007)]])
def scan(z):
    M,D=bare.m,bare.d
    m,d=blocks,buf
    bare.m,bare.d=m,d
    d.mocap_quat[3:]=np.roll(Rotation.from_matrix(G).as_quat(),1)
    pairs={}
    try:
        ids=[m.geom(n).id for n in ('switch','press','shoe')]
        for j,t in enumerate(z['t']):
            d.mocap_pos[3:]=panel(parts(z['logkey'][j]))
            d.mocap_pos[2]=z['rack'][j,:3]
            d.mocap_quat[2]=z['rack'][j,3:7]
            physical(z['q'][j],z['x'][j],z['axis'][j])
            for c in d.contact:
                if c.dist>=0 or not any(g in ids for g in c.geom):continue
                pair=tuple(label(g) for g in c.geom)
                if 'switch' in pair and any('right_index' in s and ('cap' in s or 'elastomer' in s) for s in pair):continue
                if 'forearm' in pair:continue # the rigid guard radius contains the entire wrap
                pairs[pair]=max(pairs.get(pair,(0,0)),(-c.dist*1000,t))
    finally:bare.m,bare.d=M,D
    return pairs
if __name__=='__main__':print(scan(dict(np.load(dest/(sys.argv[1]+'.npz')))))

