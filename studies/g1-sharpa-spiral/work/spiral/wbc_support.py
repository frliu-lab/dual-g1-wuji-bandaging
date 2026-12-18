"""Full-body view with synchronized center of pressure and motor loads."""
from wbc_movie import *
import wbc_model
def render():
    path=work/'WBC_support.mp4'
    writer=ff.write_frames(str(path),(1920,1080),fps=25,codec='libx264',macro_block_size=1,output_params=['-crf','18','-preset','fast','-pix_fmt','yuv420p','-movflags','+faststart','-threads','3'],ffmpeg_log_level='error')
    writer.send(None)
    base=Image.new('RGB',(1920,1080),bg)
    dr=ImageDraw.Draw(base)
    dr.rectangle((40,35,47,85),fill=teal)
    label(dr,66,56,'包扎时，双脚怎样分担负荷？',43,white,True)
    label(dr,40,133,'单台 G1   /   双 Sharpa Wave',30,white,True)
    label(dr,952,133,'全身力矩控制   ·   73 个关节',24,muted,False,'rm')
    label(dr,1010,133,'足底压力中心',31,white,True)
    label(dr,1870,133,'俯视图   /   脚尖朝上',25,muted,False,'rm')
    label(dr,1010,695,'脚底垂直支撑力',25,white,True)
    for x,c,side in [(1020,teal,'左脚'),(1480,gold,'右脚')]:
        label(dr,x,752,side,24,c,True)
        dr.rounded_rectangle([x,793,x+390,805],5,fill='#294057')
    colors=[teal,gold]
    polygons=wbc_model.local_soles(m)
    h=z['body_wrench']
    traj=h[:,:,[4,3]]*np.array([-1.,1.])/h[:,:,2:3]
    def project(p,i):
        return (int(1215+i*460-p[1]*2140),int(516-p[0]*2140))
    for i,p in enumerate(polygons):
        points=[project(v,i) for v in p]
        dr.polygon(points,fill='#192f43',outline=colors[i],width=3)
        for x,y in points:dr.ellipse((x-6,y-6,x+6,y+6),fill=colors[i])
    frames=400
    with mj.Renderer(m,height=672,width=912,max_geom=3000) as r:
        for k in range(frames):
            j=k*40
            img=base.copy()
            dr=ImageDraw.Draw(img)
            label(dr,1880,58,f'仿真时刻   {j*.002:05.2f} s     /     2 倍速',28,teal,False,'rm')
            img.paste(view(r,z,j,cams[pair(2*k,True)[0]]),(40,163))
            for i in range(2):
                x=1020+i*460
                normal=h[j,i,2]
                route=[project(p,i) for p in traj[max(0,j-250):j+1:2,i]]
                if len(route)>1:dr.line(route,fill=colors[i],width=4)
                a,b=route[-1]
                dr.ellipse((a-10,b-10,a+10,b+10),fill=white,outline=colors[i],width=3)
                label(dr,x+385,751,f'{normal:.1f} N',32,white,True,'rm')
                dr.rounded_rectangle([x,793,x+int(min(390,normal*390/350)),805],5,fill=colors[i])
            ratios=abs(z['body_motor'][j]/z['body_caps'])
            for i,(name,l,r0) in enumerate([('双腿',0,12),('腰部',12,15),('右臂',15,22),('左臂',22,29)]):
                x=40+466*i
                label(dr,x,911,name+'  ·  最大力矩占比',24,muted)
                label(dr,x,963,f'{ratios[l:r0].max():.1%}',36,white,True)
            label(dr,40,1033,'白点是各脚压力中心，彩线记录过去 0.5 秒。足底轮廓由五个支撑点构成，力矩占比按各关节的模型上限计算。',22,muted)
            label(dr,1880,1033,'仿真数据  /  未经实机验证',22,muted,False,'rm')
            if k in [70,130,232,320]:img.resize((1152,648)).save(work/f'support{k}.jpg',quality=95)
            writer.send(img.tobytes())
    writer.close()
    stream=ff.read_frames(str(path))
    meta=next(stream)
    assert meta['size']==(1920,1080) and meta['fps']==25
    n=0
    for frame in stream:
        v=np.frombuffer(frame,dtype=np.uint8).reshape(1080,1920,3)
        assert v[163:835:5,40:952:5,1].std()>15
        n+=1
    assert n==frames
    print(path.name,n,path.stat().st_size)
if __name__=='__main__':render()

