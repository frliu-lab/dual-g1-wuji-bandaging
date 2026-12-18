from coupled import *
from compare import label,bg,white,teal,muted,gold,Image,ImageDraw,ff
from studio import camera,decor,geom,box,line,blue,cream,opt
import bare,hashlib
m=bare.m=build('bare',web=True)
d=bare.d=mj.MjData(m)
m.stat.extent=1.8
m.vis.headlight.ambient[:]=.46
m.vis.headlight.diffuse[:]=.44
m.vis.headlight.specular[:]=.08
m.vis.quality.offsamples=4
m.geom_rgba[arm]=[.70,.51,.423,1]
m.geom_rgba[roll]=[.99,.98,.92,1]
m.geom_rgba[span,3]=0
m.geom_group[caps]=0
yy,xx=np.mgrid[:512,:512]
pattern=224.+10*np.cos(xx*np.pi/4)+10*np.cos(yy*np.pi/4)+4*np.cos((xx+yy)*np.pi/8)+np.random.default_rng(7).normal(0,4,xx.shape)
pattern-=12*((xx%32<2)|(yy%32<2))
m.tex_data[:512*512*3]=np.clip(pattern[:,:,None]*[1,.996,.96],0,255).astype('uint8').ravel()
cams=[camera(175,-13,.684,center+axis*.021+up*.023),camera(139,-27,.667,[.31,0,1.018]),camera(194,-23,.54,center),camera(158,-37,.455,center+axis*.017)]
def draw_web(s,z,j):
    k=j//5
    rows=int(z['rows'][k]) if z['t'][j]<7.96 else int(z['seam'])
    x=z['web'][k,:rows+1].astype(float)
    n=unit(np.cross(np.gradient(x,axis=0),np.gradient(x,axis=1)))
    v=s.skinvert.reshape(-1,11,3);ns=s.skinnormal.reshape(-1,11,3)
    v[:rows+1]=x;v[rows+1:]=x[-1]
    ns[:rows+1]=n;ns[rows+1:]=n[-1]
    s.skinfacenum[0]=rows*20
    for i in range(rows):
        p=.79*x[i,-1]+.21*x[i,-2]
        end=.79*x[i+1,-1]+.21*x[i+1,-2]
        line(s,p,end,.00095,blue)
        line(s,x[i,-1],x[i+1,-1],.00036,[.67,.68,.63])
        line(s,x[i,0],x[i+1,0],.00031,[.8,.79,.73])
    for i in range(10):
        if j>=3980:line(s,x[-1,i],x[-1,i+1],.00056,[.17,.46,.58])
    B=d.geom_xmat[roll].reshape(3,3)
    theta=z['paid'][j]/.027
    spoke=np.cos(theta)*B[:,0]+np.sin(theta)*B[:,1]
    for sign in [-1,1]:
        hub=z['x'][j]+sign*.0591*z['axis'][j]
        line(s,hub+.012*spoke,hub+.025*spoke,.00068,blue)
        geom(s,mj.mjtGeom.mjGEOM_CYLINDER,hub,[.010,.00021,0],[.20,.25,.27],B)
        geom(s,mj.mjtGeom.mjGEOM_CYLINDER,hub+.00024*sign*z['axis'][j],[.008,.0002,0],[.08,.09,.12],B)
        for r in [.013,.018,.023]:
            p=None
            for a in np.linspace(0,np.pi*2,27):
                q=hub+r*(B[:,0]*np.cos(a)+B[:,1]*np.sin(a))
                if p is not None:line(s,p,q,.00022,[.77,.75,.68])
                p=q
    geom(s,mj.mjtGeom.mjGEOM_CYLINDER,z['x'][j]+.0565*z['axis'][j],[.02715,.00091,0],blue,B)
def view(r,z,j,cam):
    d.mocap_pos[2]=z['rack'][j,:3]
    d.mocap_quat[2]=z['rack'][j,3:7]
    physical(z['q'][j],z['x'][j],z['axis'][j])
    for g,f in zip(np.ravel(caps),z['sense'][j]):
        w=min(f/3.,1.)
        m.geom_rgba[g,:3]=(1-w)*np.array([.075,.20,.25])+w*np.array([.075,.82,.67])
    r.update_scene(d,camera=cam,scene_option=opt)
    for g in r.scene.geoms[:r.scene.ngeom]:
        if g.objtype==mj.mjtObj.mjOBJ_GEOM and g.objid==arm:g.size[:2]=.046
    decor(r.scene,j,z['x'][j],True)
    box(r.scene,np.array([0.,0.,-.01]),[8.,8.,.01],[.34,.44,.51],front,np.array([0.,1.,0.]))
    box(r.scene,np.array([0.,0.,2.2]),[8.,8.,.01],[.68,.82,.90],front,np.array([0.,1.,0.]))
    box(r.scene,np.array([2.,0.,1.]),[7.,6.,.02],[.41,.53,.61],np.array([0.,1.,0.]),np.array([0.,0.,1.]))
    box(r.scene,np.array([0.,-2.,1.]),[6.,6.,.02],[.42,.53,.61],front,np.array([0.,0.,1.]))
    if z['t'][j]>=8.04:
        B=Rotation.from_quat(np.roll(z['rack'][j,3:7],-1)).as_matrix()
        p=z['rack'][j,:3]-.119*B[:,1]
        line(r.scene,p-.007*B[:,0],p+.007*B[:,0],.003,[.37,.48,.56])
        line(r.scene,p,p-.22*B[:,2],.004,[.37,.48,.56])
    draw_web(r.scene,z,j)
    return Image.fromarray(r.render())
if __name__=='__main__':
    z=dict(np.load(folder/(sys.argv[1]+'.npz')))
    with mj.Renderer(m,height=300,width=422,max_geom=2800) as r:
        a=Image.new('RGB',(1266,900))
        for i,k in enumerate([0,16,45,64,103,127,168,205,277]):
            a.paste(view(r,z,k*20,cams[[0,1,2,0,1,0,1,0,3][i]]),(i%3*422,i//3*300))
        a.save(folder/'frames.jpg',quality=94)

