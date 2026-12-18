from touch import *
from compare import label,bg,white,teal,muted,gold,Image,ImageDraw,ff
from studio import camera,decor,geom,box,line,blue,cream,opt
import hashlib
stored=json.loads((folder/'checks.json').read_text())
assert stored['pass'] and stored['nominal_sha256']==hashlib.sha256((folder/'nominal.npz').read_bytes()).hexdigest()
z=dict(np.load(folder/'nominal.npz'))
m.stat.extent=1.8
m.vis.headlight.ambient[:]=.45
m.vis.headlight.diffuse[:]=.46
m.vis.headlight.specular[:]=.08
m.vis.quality.offsamples=4
m.geom_rgba[arm]=[.7,.51,.423,1]
m.geom_rgba[roll]=[.99,.98,.92,1]
m.geom_rgba[sleeves]=[.135,.305,.38,1]
m.geom_rgba[span]=[.95,.95,.91,1]
m.geom_group[span]=0
m.geom_group[caps]=0
cams=[camera(175,-13,.684,center+axis*.021+up*.023),camera(143,-27,.666,[.31,0,1.018]),camera(193,-21,.517,center)]
ys=(z['x']-center)@axis
az=np.maximum.accumulate(z['phi'])
rot=np.cumsum(z['rotor']*.002,axis=0)
def gauze(s,j):
    phi=z['phi'][j]
    # The already laid strip keeps its axial position from the spool history.
    R=.047
    w=.021
    upper=.224
    step=2*np.pi/46
    basis=np.column_stack([front,-up,axis])
    y=ys[j]
    geom(s,mj.mjtGeom.mjGEOM_CYLINDER,center+axis*(upper+y)/2,[R-.00018,(upper-y)/2,0],cream,basis)
    aa=phi-step*np.arange(545)
    hh=np.interp(aa,az[:j+1],ys[:j+1])+np.maximum(az[0]-aa,0)*.023/(2*np.pi)
    for i in range(len(aa)-1):
        if hh[i]>upper:break
        ang=aa[i]-.5*step
        h=(hh[i]+hh[i+1])/2
        ww=min(w,(upper-h+w)/2)
        mid=center+axis*(h-w+ww)+radial(ang)*(R-.00049)
        box(s,mid,[ww,.5*R*step+.00013,.00055],cream,axis,radial(ang+np.pi/2))
        dh=-w+.0022
        p=center+axis*(hh[i]+dh)+radial(aa[i])*(R+.00005)
        q=center+axis*(hh[i+1]+dh)+radial(aa[i+1])*(R+.00005)
        line(s,p,q,.00078,blue)
    M=d.geom_xmat[span].reshape(3,3)
    for sign in [-1,1]:
        a=d.geom_xpos[span]+sign*.019*M[:,0]
        b=M[:,1]*m.geom_size[span,1]
        line(s,a-b,a+b,.00083,blue if sign<0 else [.74,.8,.8])
    # Rim and rotating sleeve witness marks.
    A=z['axis'][j]
    basis=d.geom_xmat[roll].reshape(3,3)
    for i,sign in enumerate([-1,1]):
        p=z['x'][j]+A*sign*.042
        for off in [-.018,.018]:
            geom(s,mj.mjtGeom.mjGEOM_CYLINDER,p+A*off,[.0273,.0012,0],[.36,.75,.75],basis)
        a=rot[j,i]
        for da in [0,np.pi]:
            mark=p+.027*(np.cos(a+da)*basis[:,0]+np.sin(a+da)*basis[:,1])
            line(s,mark-.016*A,mark+.016*A,.00084,[.92,.8,.45])
        geom(s,mj.mjtGeom.mjGEOM_CYLINDER,p+A*sign*.0211,[.012,.0006,0],[.06,.14,.2],basis)
def view(r,j,cam):
    physical(z['q'][j],z['x'][j],z['axis'][j])
    for g,f in zip(np.ravel(caps),z['sense'][j]):
        w=min(f/3.,1.)
        m.geom_rgba[g,:3]=(1-w)*np.array([.075,.20,.25])+w*np.array([.075,.82,.67])
    r.update_scene(d,camera=cam,scene_option=opt)
    # Render skin inside the wrap, retain the larger collision envelope for fitting.
    for g in r.scene.geoms[:r.scene.ngeom]:
        if g.objtype==mj.mjtObj.mjOBJ_GEOM and g.objid==arm:g.size[:2]=.045
    decor(r.scene,j,z['x'][j],True)
    gauze(r.scene,j)
    return Image.fromarray(r.render())
def canvas(k,a,b,detail):
    j=k*20
    img=Image.new('RGB',(1920,1080),bg)
    dr=ImageDraw.Draw(img)
    dr.rectangle([40,35,47,83],fill=teal)
    label(dr,69,56,'前臂螺旋包扎',45,white,True)
    label(dr,385,59,'单台 G1  ×  双 Sharpa Wave',30,muted)
    label(dr,1880,58,f'{k/25:05.2f}  /  08.00 s    ·    {k+1:03d} / 200 帧',28,white,False,'rm')
    label(dr,40,127,'真人示范' if not detail else '双手近景',32,white,True)
    label(dr,924,127,'有来医生   ·   原片 01:15–01:23' if not detail else '亮绿色表示指腹受力',23,muted,False,'rm')
    label(dr,968,127,'机器人仿真' if not detail else '侧面视角',32,teal,True)
    label(dr,1880,127,'指腹触觉反馈   /   双端握套卷轴',24,muted,False,'rm')
    img.paste(a,(40,163));img.paste(b,(968,163))
    dr.rectangle([40,857,1880,862],fill='#33465b')
    dr.rectangle([40,857,40+round(k*1840/199),862],fill=teal)
    for time0,time1 in stored['nominal']['simultaneous_all_six_over_0_8_N_s']:
        dr.rectangle([40+round(time0*1840/7.96),854,40+round(time1*1840/7.96),865],fill=gold)
    tick=40+round(k*1840/199)
    dr.ellipse([tick-9,851,tick+9,869],fill=white)
    fn=z['sense'][j].reshape(2,3)
    for x,v,name in [(40,fn[0],'右手'),(502,fn[1],'左手')]:
        label(dr,x,907,name+'  ·  指腹法向力',24,muted)
        for ii,f in enumerate(v):
            px=x+130*ii
            label(dr,px,954,['拇','食','中'][ii],22,muted)
            label(dr,px+32,954,f'{f:.1f} N',22,white,True)
            dr.rectangle([px,981,px+107,988],fill='#33465b')
            if f>.03:dr.rectangle([px,981,px+int(min(1,f/7)*107),988],fill=teal)
    label(dr,970,907,'绷带张力',24,muted)
    label(dr,970,960,f"{z['tension'][j]:.2f} N",36,white,True)
    label(dr,1240,907,'本段绕带',24,muted)
    label(dr,1240,960,f"{(z['phi'][j]-z['phi'][0])/(2*np.pi):.2f} 圈",36,white,True)
    both=np.min(z['fn'][j])>.8
    label(dr,1520,907,'握持状态',24,muted)
    label(dr,1520,960,'双手交接' if both else ('右手持卷' if fn[0].sum()>fn[1].sum() else '左手持卷'),36,gold if both else teal,True)
    label(dr,40,1034,'仿真条件：双臂跟踪参考动作，指尖软垫反馈调节握力，卷轴自由运动。绷带采用弹性模型，已绕部分假设贴合。'.replace('仿真条件：',''),22,muted)
    label(dr,1880,1034,'仿真数据  /  未经实机验证',22,muted,False,'rm')
    return img
def run(test=False,detail=False):
    name='Sharpa_grip_closeup' if detail else 'Human_G1_Sharpa_tactile'
    if not detail:
        video=ff.read_frames(str(out/'forearm_spiral_75s_83s.mp4'),pix_fmt='rgb24')
        meta=next(video)
        assert meta['fps']==25 and meta['size']==(1280,720)
    if not test:
        writer=ff.write_frames(str(folder/(name+'.mp4')),(1920,1080),fps=25,codec='libx264',macro_block_size=1,output_params=['-crf','16','-preset','fast','-movflags','+faststart','-threads','4'],ffmpeg_log_level='error')
        writer.send(None)
    with mj.Renderer(m,height=672,width=912,max_geom=3000) as r:
        for k in range(200):
            if not detail:
                src=Image.frombytes('RGB',(1280,720),next(video))
                a=src.crop((302,0,1279,720)).resize((912,672),Image.Resampling.LANCZOS)
            if test and k not in (16,47,62,90,116,162,185):continue
            if detail:a=view(r,k*20,cams[2])
            b=view(r,k*20,cams[1 if detail else 0])
            img=canvas(k,a,b,detail)
            if k in (16,47,62,90,116,162,185):img.resize((1152,648)).save(folder/(name+str(k)+'.jpg'),quality=94)
            if not test:writer.send(img.tobytes())
    if not test:writer.close()
    if not detail:video.close()
if __name__=='__main__':run('--test' in sys.argv,'--detail' in sys.argv)

