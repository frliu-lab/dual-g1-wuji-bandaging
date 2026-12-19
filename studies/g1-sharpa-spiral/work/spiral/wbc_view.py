from wbc_sim import *
from compare import label,bg,white,teal,muted,gold,Image,ImageDraw,ff
from studio import camera,decor,geom,box,line,blue,cream,opt
import bare,hashlib
from manual_audit import settools
from manual_scene import build
import os
refinement=int(os.environ.get('NIP_VIEW_SUBDIVISIONS','0'))
m=bare.m=build('bare',web=True,tools=True,refine=refinement)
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
    opened=int(z['logkey'][j,2])
    cut=opened>0
    allx=z['web'][k,:rows+1].astype(float)
    if refinement:
        from nip_surface import patch
        assert refinement==int(z['refine'])
        first,x=patch(z,k)
        n=unit(np.cross(np.gradient(x,axis=0),np.gradient(x,axis=1)))
        for side,sign in ((6,1),(7,-1)):
            s.skinfacenum[side]=2*(x.shape[0]-1)*(x.shape[1]-1)
            adr=int(s.skinvertadr[side])
            end=adr+x.size//3
            s.skinvert.reshape(-1,3)[adr:end]=x.reshape(-1,3)
            s.skinnormal.reshape(-1,3)[adr:end]=sign*n.reshape(-1,3)
        jj=(9.79*refinement)
        ri=int(jj)
        band=x[:,ri]*(1.-(jj-ri))+x[:,ri+1]*(jj-ri)
        for i in range(len(x)-1):
            line(s,band[i],band[i+1],.00095,blue)
            for c in (0,-1):line(s,x[i,c],x[i+1,c],.00034,[.74,.74,.70])
        if first==0:
            for i in range(x.shape[1]-1):line(s,x[0,i],x[0,i+1],.00055,[.16,.52,.48])
        allx=allx[:first+1]
    for index,x in enumerate([allx[:56],allx[56:]] if cut else [allx,allx[:0]]):
        end=len(x)-1
        s.skinfacenum[index+2]=s.skinfacenum[index]=max(0,end*20)
        if end<1:continue
        n=unit(np.cross(np.gradient(x,axis=0),np.gradient(x,axis=1)))
        v=s.skinvert.reshape(-1)[:6*120*11*3].reshape(6,120,11,3)[index]
        ns=s.skinnormal.reshape(-1)[:6*120*11*3].reshape(6,120,11,3)[index]
        v[:end+1]=x;v[end+1:]=x[-1]
        ns[:end+1]=n;ns[end+1:]=n[-1]
        s.skinvert.reshape(-1)[:6*120*11*3].reshape(6,120,11,3)[index+2]=v
        s.skinnormal.reshape(-1)[:6*120*11*3].reshape(6,120,11,3)[index+2]=-ns
        for i in range(end):
            p=.79*x[i,-1]+.21*x[i,-2]
            e=.79*x[i+1,-1]+.21*x[i+1,-2]
            line(s,p,e,.00095,blue)
            for c in (0,-1):line(s,x[i,c],x[i+1,c],.00034,[.74,.74,.70])
        for i in range(10):
            if not index:
                line(s,x[0,i],x[0,i+1],.00055,[.16,.52,.48])
                if cut and i+1<opened:line(s,x[-1,i],x[-1,i+1],.00056,[.17,.46,.58])
        if not cut and len(x)>=57:
            for i in range(0,10,2):line(s,.5*(x[55,i]+x[56,i]),.5*(x[55,i+1]+x[56,i+1]),.0005,[.35,.45,.5])
    # Only the uncut columns bridge the two pieces during progressive separation.
    s.skinfacenum[4]=s.skinfacenum[5]=0
    if 0<opened<11:
        band=allx[55:57].copy()
        x=band[:,opened:]
        if x.shape[1]>1:
            normals=unit(np.cross(np.gradient(x,axis=0),np.gradient(x,axis=1)))
            for h,sign in [(4,1),(5,-1)]:
                s.skinfacenum[h]=2*(10-opened)
                v=s.skinvert.reshape(-1)[:6*120*11*3].reshape(6,120,11,3)[h]
                ns=s.skinnormal.reshape(-1)[:6*120*11*3].reshape(6,120,11,3)[h]
                v[:2,:x.shape[1]]=x
                ns[:2,:x.shape[1]]=sign*normals
        if opened<9:line(s,.79*band[0,-1]+.21*band[0,-2],.79*band[1,-1]+.21*band[1,-2],.00095,blue)
        for i in range(opened,10,2):
            line(s,band[:,i].mean(0),band[:,i+1].mean(0),.0005,[.35,.45,.5])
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
    d.qpos[:]=z['body_q'][j]
    C,R,a=settools(m,d,z["tool"][j])
    physical(z['q'][j],z['x'][j],z['axis'][j])
    for g,f in zip(np.ravel(caps),z['sense'][j]):
        if g in caps[0] and 8.<z['t'][j]<19.24:f=z["dynamics"][j,13+caps[0].index(g)]
        w=min(f/3.,1.)
        if g==caps[0][0] and z['t'][j]>=19.24:w=min(z['logkey'][j,1]/.18,1.)
        m.geom_rgba[g,:3]=(1-w)*np.array([.075,.20,.25])+w*np.array([.075,.82,.67])
    r.update_scene(d,camera=cam,scene_option=opt)
    for g in r.scene.geoms[:r.scene.ngeom]:
        if g.objtype==mj.mjtObj.mjOBJ_GEOM and g.objid==arm:g.size[:2]=.046
    decor(r.scene,j,z['x'][j],True)
    ground=float(z['floor_z'])
    box(r.scene,np.array([0.,0.,ground-.01]),[8.,8.,.01],[.31,.39,.45],front,np.array([0.,1.,0.]))
    if cam.distance>1.55:
        for u in np.arange(-1.,1.8,.4):
            line(r.scene,np.array([u,-1.7,ground]),np.array([u,1.7,ground]),.00085,[.245,.33,.387])
            line(r.scene,np.array([-1.,u,ground]),np.array([1.7,u,ground]),.00085,[.245,.33,.387])
        for y0 in [-.1185,.1185]:
            for dist,tint in [(.15,[.274,.354,.412]),(.126,[.22,.28,.332]),(.108,[.163,.204,.257])]:
                geom(r.scene,mj.mjtGeom.mjGEOM_ELLIPSOID,np.array([.046,y0,ground+.0005]),[dist,dist*.46,.0017-dist*.009],tint)
    box(r.scene,np.array([0.,0.,2.2]),[8.,8.,.01],[.68,.82,.90],front,np.array([0.,1.,0.]))
    box(r.scene,np.array([2.,0.,1.]),[7.,6.,.02],[.41,.53,.61],np.array([0.,1.,0.]),np.array([0.,0.,1.]))
    box(r.scene,np.array([0.,-2.,1.]),[6.,6.,.02],[.42,.53,.61],front,np.array([0.,0.,1.]))
    s=r.scene
    if cam.elevation<22:
        box(s,np.array([.415,0.,.714]),[.247,.45,.016],[.23,.34,.39],front,np.array([0.,1,0]))
        for side in [-1,1]:
            for x in [.20,.62]:
                box(s,np.array([x,.418*side,.35]),[.019,.019,.35],[.21,.26,.28],front,np.array([0.,1,0]))
    if cam.elevation<22 or 10.6<=z['t'][j]<=19.24:
        ex,ey,ez=R.T
        for i in range(2):
            angle=a*i
            bx=np.cos(angle)*ex-np.sin(angle)*ey
            by=np.sin(angle)*ex+np.cos(angle)*ey
            face=(i*2-1)*ez*.00055
            steel=[.68,.75,.81] if i else [.4,.54,.61]
            box(s,C+face+by*.085,[.00155,.085,.00051],steel,bx,by)
            line(s,C+face,C+face+.167*by,.00082,[.92,.95,.98])
            g=d.geom_xpos[m.geom(f'grip{i}').id]
            color=[.92,.36,.10] if i else [.055,.40,.45]
            knee=C+face*5+bx*(.063 if i else .086)-by*.055
            line(s,C+face,knee,.0035,steel)
            line(s,knee,g,.004,steel)
            line(s,g-.018*ey,g+.018*ey,.0055,color)
            for yy in ([-.012,.012] if i else [0.]):
                mid=g+yy*ey+(.0067 if i==0 else -.0067)*ex
                edge=mid+.0058*(np.outer(np.cos(a0),ey)+np.outer(np.sin(a0),ez))
                for n in range(12):line(s,edge[n-1],edge[n],.00095,color)
            line(s,g-.014*ey+.020*ez,g+.014*ey+.020*ez,.006,color)
            for side in [-1,1]:line(s,g+.014*ey*side,g+.014*ey*side+.020*ez,.0046,color)
        line(s,C+.035*ex-.017*ey,C+.035*ex-.017*ey+.02*ez,.005,steel)
        line(s,C+.027*ex-.017*ey+.020*ez,C+.051*ex-.017*ey+.020*ez,.006,[.18,.24,.30])
        geom(s,mj.mjtGeom.mjGEOM_CYLINDER,C,[.006,.003,0],[.14,.19,.22],R)
        geom(s,mj.mjtGeom.mjGEOM_CYLINDER,C,[.003,.0036,0],[.8,.82,.85],R)
    draw_web(s,z,j)
    return Image.fromarray(r.render())






