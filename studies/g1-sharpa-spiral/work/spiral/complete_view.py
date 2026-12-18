from coupled import *
from compare import label,bg,white,teal,muted,gold,Image,ImageDraw,ff
from studio import camera,decor,geom,box,line,blue,cream,opt
import bare,hashlib
from fixture import parts,key,panel,Fend,G,dest
from complete_scene import build
m=bare.m=build('bare',web=True,tools=True)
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
    rows=int(z['rows'][k])
    cut=z['t'][j]>=z['cut_time']
    allx=z['web'][k,:rows+1].astype(float)
    for index,x in enumerate([allx[:53],allx[53:]] if cut else [allx,allx[:0]]):
        end=len(x)-1
        s.skinfacenum[index]=max(0,end*20)
        if end<1:continue
        n=unit(np.cross(np.gradient(x,axis=0),np.gradient(x,axis=1)))
        v=s.skinvert.reshape(2,120,11,3)[index]
        ns=s.skinnormal.reshape(2,120,11,3)[index]
        v[:end+1]=x;v[end+1:]=x[-1]
        ns[:end+1]=n;ns[end+1:]=n[-1]
        for i in range(end):
            p=.79*x[i,-1]+.21*x[i,-2]
            e=.79*x[i+1,-1]+.21*x[i+1,-2]
            line(s,p,e,.00095,blue)
            for c in (0,-1):line(s,x[i,c],x[i+1,c],.00034,[.74,.74,.70])
        for i in range(10):
            if not index:
                line(s,x[0,i],x[0,i+1],.00055,[.16,.52,.48])
                if cut:line(s,x[-1,i],x[-1,i+1],.00056,[.17,.46,.58])
        if not cut and rows>=53:
            for i in range(0,10,2):line(s,.5*(x[52,i]+x[53,i]),.5*(x[52,i+1]+x[53,i+1]),.0005,[.35,.45,.5])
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
    d.mocap_pos[3:]=panel(parts(z["logkey"][j]))
    d.mocap_quat[3:]=np.roll(Rotation.from_matrix(G).as_quat(),1)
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
    if z['t'][j]>=10.44:
        B=Rotation.from_quat(np.roll(z['rack'][j,3:7],-1)).as_matrix()
        p=z['rack'][j,:3]-.119*B[:,1]
        line(r.scene,p-.007*B[:,0],p+.007*B[:,0],.003,[.37,.48,.56])
        line(r.scene,p,p-.22*B[:,2],.004,[.37,.48,.56])
    s=r.scene
    force,h,load,b,u=z['logkey'][j]
    metal=[.23,.33,.40]
    lime=[.12,.8,.59]
    orange=[.94,.58,.14]
    ex,ey,_=Fend
    button,head,blade=parts(z['logkey'][j])
    box(s,panel(button),[.003,.007,.007],lime if force>.5 else orange,ex,ey)
    box(s,panel(key+[.015,0,0]),[.006,.012,.011],metal,ex,ey)
    line(s,panel(key+[.015,0,0]),panel(key+[.015,-.125,0]),.005,metal)
    box(s,panel(head),[.006,.066,.010],metal,ex,ey)
    box(s,panel(head-[.005,0,0]),[.0015,.066,.010],lime if load>.1 else [.24,.49,.57],ex,ey)
    box(s,panel(blade),[.004,.065,.003],orange,ex,ey)
    if b>0 and h<.055:
        p=blade+[.004,-.059+.118*b/11.,0]
        box(s,panel(p),[.004,.005,.004],[.97,.90,.71],ex,ey)
    line(s,panel(head),panel([.30,-.013,-.004]),.005,metal)
    box(s,panel([.32,-.013,-.004]),[.025,.024,.018],metal,ex,ey)
    # Workstation frame and feet for the switch, sliding tray and press.
    motor=panel([.32,-.013,-.004])
    stand=panel(key+[.015,-.125,0])
    for pt,thick in [(motor,.014),(stand,.007)]:
        foot=np.array([pt[0],pt[1],.015])
        line(s,pt,foot,thick,metal)
        box(s,foot,[.067,.058,.012],[.22,.31,.37],front,np.array([0,1.,0]))
    if z['t'][j]>=10.44:
        foot=p-.22*B[:,2]
        line(s,foot,np.array([foot[0],foot[1],.012]),.005,metal)
    draw_web(s,z,j)
    return Image.fromarray(r.render())

