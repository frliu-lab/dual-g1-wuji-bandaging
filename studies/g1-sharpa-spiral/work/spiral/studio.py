from solve import *
from PIL import Image,ImageDraw,ImageFont
import imageio_ffmpeg as ff
from functools import lru_cache
m.stat.extent=1.8
m.vis.headlight.ambient[:]=.44
m.vis.headlight.diffuse[:]=.48
m.vis.headlight.specular[:]=.09
m.vis.quality.offsamples=4
m.geom_rgba[arm]=[.70,.51,.423,1]
m.geom_rgba[roll]=[.99,.98,.92,1]
opt=mj.MjvOption()
opt.geomgroup[3]=0
opt.flags[mj.mjtVisFlag.mjVIS_JOINT]=0
def camera(az,ele,dist,ctr):
    cam=mj.MjvCamera()
    cam.lookat[:]=ctr
    cam.azimuth=az
    cam.elevation=ele
    cam.distance=dist
    return cam
cams=[camera(175,-13,.677,center+axis*.021+up*.024),camera(144,-23,.695,[.28,0,1.018]),camera(190,-22,.53,center)]
qs=np.load(out/'G1_Sharpa.npz')['q']
identity=np.eye(3)
def geom(scene,kind,pos,size,color,mat=identity):
    g=scene.geoms[scene.ngeom]
    scene.ngeom+=1
    mj.mjv_initGeom(g,kind,np.array(size,float),pos,mat.flatten(),np.array([*color,1.],np.float32))
    g.specular=.06
    return g
def line(scene,a,b,r,color):
    g=geom(scene,mj.mjtGeom.mjGEOM_CAPSULE,a,[r]*3,color)
    mj.mjv_connector(g,mj.mjtGeom.mjGEOM_CAPSULE,r,a,b)
def box(scene,p,size,color,ex,ey):
    return geom(scene,mj.mjtGeom.mjGEOM_BOX,p,size,color,np.column_stack([ex,ey,np.cross(ex,ey)]))
blue=[.073,.365,.54]
cream=[.96,.956,.91]
skin=[.70,.51,.423]
def coord(phi):
    return .035-.031*(phi-phase[0])/(2*np.pi)
def decor(scene,k,reel,background_only=False):
    # Studio backdrop
    box(scene,np.array([-1.,0,1.]),[10.,10.,.02],[.41,.53,.61],np.array([0.,1.,0.]),np.array([0.,0.,1.]))
    geom(scene,mj.mjtGeom.mjGEOM_ELLIPSOID,np.array([.012,0.,1.218]),[.046,.052,.056],[.058,.087,.118])
    box(scene,np.array([0.,3.,1.]),[6.,6.,.02],[.42,.53,.61],np.array([1.,0.,0.]),np.array([0.,0.,1.]))
    # Anatomical reference proxy, with the elbow to the left
    elbow=center-.275*axis
    line(scene,elbow,elbow+np.array([.013,-.30,.009]),.048,skin)
    wrist=center+.25*axis
    geom(scene,mj.mjtGeom.mjGEOM_ELLIPSOID,wrist+.063*axis,[.054,.032,.090],skin,np.column_stack([front,-up,axis]))
    for i in range(4):
        start=wrist+.114*axis+(.030-.020*i)*front
        joint=start+(.041-.004*abs(i-1))*axis+.012*up
        line(scene,start,joint,.012-.00055*i,skin)
        line(scene,joint,joint+.027*up+.018*axis,.011-.00055*i,skin)
    line(scene,wrist+.045*axis+.037*front,wrist+.09*axis+.058*front+.034*up,.016,skin)
    if background_only:return
    # Pre-existing wraps and new coils. The free span is an internal tangent.
    theta=phase[k]
    R=.047
    lag=np.arccos((R+roll_radius)/orbit)
    p=theta-lag
    w=.0488
    n=42
    dt=2*np.pi/n
    # cover the existing distal gauze with a continuous cylinder
    y=coord(theta)
    upper=.225
    basis=np.column_stack([front,-up,axis])
    geom(scene,mj.mjtGeom.mjGEOM_CYLINDER,center+axis*(y+upper)*.5,[R-.00015,(upper-y)/2,0],cream,basis)
    for i in range(int(np.ceil((upper-y)/.031*n))):
        a=p-i*dt
        h=y+.031*i/n
        if h>upper:break
        normal=radial(a-dt*.5)
        tangent=radial(a-dt*.5+np.pi/2)
        mid=center+normal*(R-.00055)+axis*(h+.0155/n)
        if h>upper-w:
            mid-=axis*((h+w-upper)/2)
        box(scene,mid,[min(w,(upper-h+w)/2),.5*R*dt+.00013,.00057],cream,axis,tangent)
        for dh,col,r in [(-w+.0026,blue,.00098),(-w+.0006,[.8,.79,.73],.00057)]:
            a1=center+axis*(h+dh)+radial(a)*(R+.00008)
            a2=center+axis*(h+dh+.031/n)+radial(a-dt)*(R+.00008)
            line(scene,a1,a2,r,col)
    a=center+axis*y+radial(p)*R
    b=reel-radial(p)*roll_radius
    tangent=(b-a)/np.linalg.norm(b-a)
    box(scene,(a+b)/2,[w,np.linalg.norm(b-a)/2,.00052],cream,axis,tangent)
    line(scene,a-axis*(w-.0026),b-axis*(w-.0026),.001,blue)
    for sign in (-1,1):
        geom(scene,mj.mjtGeom.mjGEOM_CYLINDER,reel+axis*sign*(w-.0026),[roll_radius+.00023,.0011,0],blue,basis)
def frame(renderer,k,cam):
    pos,_=reference(k)
    update(qs[k],pos)
    mj.mj_forward(m,d)
    renderer.update_scene(d,camera=cam,scene_option=opt)
    decor(renderer.scene,k,pos)
    return Image.fromarray(renderer.render())
if __name__=='__main__':
    with mj.Renderer(m,height=310,width=440,max_geom=3000) as r:
        sheet=Image.new('RGB',(1320,930))
        for i,k in enumerate([0,17,40,56,66,83,97,118,159]):
            view=frame(r,k,cams[1 if i==7 else 2 if i==8 else 0])
            sheet.paste(view,(440*(i%3),310*(i//3)))
        sheet.save(out/'check.jpg',quality=91)

