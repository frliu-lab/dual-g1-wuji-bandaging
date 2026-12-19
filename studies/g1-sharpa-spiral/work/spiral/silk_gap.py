"""Check proposed changes on the previous cloth geometry. No physical acceptance."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from nip_right import *
from nip_surface import material_mesh
import hand_tool,sys
def calc(z,dq,interval=2):
    spline=CubicSpline(T,dq,bc_type='clamped')
    worst={}
    rigid={}
    for k in range(2560,2670,interval):
        j=k*5
        d.qpos[:]=z['body_q'][j]
        settools(m,d,z['tool'][j])
        bare.physical(z['q'][j]+spline(j/500),z['x'][j],z['axis'][j])
        for c in d.contact:
            if not bare.check(c):continue
            pair=tuple(bare.label(g) for g in c.geom)
            if not any('right_pinky' in g or 'right_ring' in g for g in pair):continue
            rigid[pair]=min(rigid.get(pair,(10.,0)),(float(c.dist*1e3),k))
        mesh=material_mesh(z,k)
        for name,b,_,p,n,gap in hand_tool.closest(m,d,z['web'][k],z['rows'][k],11,'right',grid=7,surface=mesh):
            worst[name]=min(worst.get(name,(10.,0)),(float(gap*1e3),k))
    return [(a,round(g,3),k) for a,(g,k) in worst.items() if 'thumb' not in a],sorted((round(g,3),k,a) for a,(g,k) in rigid.items())[:2]
if __name__=='__main__':
    prepare()
    m.geom_size[bare.arm,0]=.046
    m.geom_margin[:]=.0025
    z=load('mesh4v1');z['refine']=4
    for name in sys.argv[1:]:
        f=name.split('@');dq=np.load(root/(f[0]+'.npz'))['dq'].copy()
        if len(f)>1:dq[:,20:29]*=float(f[1])
        print(name,calc(z,dq),flush=True)
