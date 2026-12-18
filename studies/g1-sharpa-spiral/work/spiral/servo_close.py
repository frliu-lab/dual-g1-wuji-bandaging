"""Show the fast cutting stroke and the paired ablation at 1/4 speed."""
from servo_movie import *
def render():
    base=dict(np.load(work/'control.npz'))
    assert (base['bonds'][:,55]<0).all()
    path=work/'Servo_close.mp4'
    writer=ff.write_frames(str(path),(1920,1080),fps=25,codec='libx264',macro_block_size=1,output_params=['-crf','16','-preset','fast','-movflags','+faststart','-threads','3'],ffmpeg_log_level='error')
    writer.send(None)
    samples=list(range(2010,2100))+list(range(2630,2870))
    with mj.Renderer(m,height=672,width=912,max_geom=3000) as r:
        for i,k in enumerate(samples):
            img=Image.new('RGB',(1920,1080),bg)
            dr=ImageDraw.Draw(img)
            cut=k<2100
            j=k*5
            title='剪刃闭合与布带分离' if cut else '右拇指抹压对照'
            label(dr,40,57,title,43,white,True)
            label(dr,1880,57,f'仿真时刻   {k/100:.2f} s     /     0.25 倍速',28,teal,False,'rm')
            label(dr,40,125,'双手配合' if cut else '对照组  ·  省略抹压',29,muted,True)
            label(dr,968,125,'裁切线近景' if cut else '实验组  ·  右拇指抹压',29,teal,True)
            a=view(r,z if cut else base,j,cams[6 if cut else 9])
            b=view(r,z,j,cams[14 if cut else 9])
            img.paste(a,(40,163));img.paste(b,(968,163))
            if cut:
                angle=np.degrees(z['tool'][j,12])
                label(dr,40,896,f'剪刃夹角   {angle:.2f}°',32,white,True)
                count=int(z['logkey'][j,2])
                label(dr,968,896,f'已剪开   {count} / 11 列',32,teal,True)
                label(dr,1880,896,f"摩擦利用率   {z['dynamics'][j,50:53].max():.1%}",30,white,False,'rm')
                note=f'右手三指夹住弹簧剪。剪刃与前臂模型间距为 {distance[j]:.1f} mm，剪柄接触力来自仿真。'
            else:
                label(dr,40,896,'带尾粘接点   0 / 11',32,white,True)
                count=int((z['bonds'][k,55]>=0).sum())
                label(dr,968,896,f'带尾粘接点   {count} / 11',32,teal,True)
                load=z['logkey'][j,1]
                label(dr,1880,896,f'接触力   {load:.3f} N',30,white,False,'rm')
                note='两次仿真使用相同的取卷、绕带和裁切动作。右侧保留抹压动作，蓝线标出带尾。'
            for n in range(11):
                x=968+83*n
                dr.rounded_rectangle((x,950,x+73,966),4,fill=teal if (n<count if cut else z['bonds'][k,55,n]>=0) else '#33465b')
            label(dr,40,1027,note,24,muted)
            label(dr,1880,1027,'下方剖视  /  隐藏桌面  /  未经实机验证',22,muted,False,'rm')
            if k in (2055,2800):img.resize((1152,648)).save(work/f'close{k}.jpg',quality=94)
            writer.send(img.tobytes())
    writer.close()
    frames=ff.read_frames(str(path))
    meta=next(frames)
    assert meta['size']==(1920,1080) and meta['fps']==25
    n=0
    for frame in frames:
        v=np.frombuffer(frame,dtype=np.uint8).reshape(1080,1920,3)
        assert min(v[163:835,x:x+912:6,1].std() for x in (40,968))>15
        n+=1
    assert n==len(samples)
    print(path.name,n)
if __name__=='__main__':render()




