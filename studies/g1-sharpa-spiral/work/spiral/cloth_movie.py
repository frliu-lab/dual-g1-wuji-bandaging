from cloth_view import *
stats=json.loads((folder/'results.json').read_text())
assert stats['pass']
assert stats['nominal_sha256']==hashlib.sha256((folder/'wrap3.npz').read_bytes()).hexdigest()
z=dict(np.load(folder/'wrap3.npz'))
cams.extend([camera(170,-81,.61,[.30,0,.98]),camera(205,74,.337,[.363,-.014,.996])])
def canvas(k,a,b,detail):
    j=k*20
    post=k>=200
    img=Image.new('RGB',(1920,1080),bg)
    dr=ImageDraw.Draw(img)
    dr.rectangle([40,35,47,83],fill=teal)
    label(dr,69,56,'前臂螺旋包扎',45,white,True)
    label(dr,386,59,'单台 G1  ×  双 Sharpa Wave',30,muted)
    label(dr,1880,58,f'{k/25:05.2f}  /  11.20 s    ·    {k+1:03d} / 280 帧',28,white,False,'rm')
    label(dr,40,127,('放置余卷' if k<222 else '双手撤离') if post else '正面近景' if detail else '真人示范',32,white,True)
    label(dr,920,127,'仿真延长段  ·  原片已结束' if post else '绿色表示指腹受力' if detail else '有来医生   ·   原片 01:15–01:23',23,gold if post else muted,False,'rm')
    label(dr,968,127,'带尾贴合检查' if post else '侧面视角' if detail else '机器人仿真',32,teal,True)
    label(dr,1880,127,'下方视角   /   蓝线标记末端' if post else '直接抓卷   /   末端加强的自粘布带',24,muted,False,'rm')
    img.paste(a,(40,163));img.paste(b,(968,163))
    dr.rectangle([40,857,1880,862],fill='#33465b')
    dr.rectangle([40,857,40+round(k*1840/279),862],fill=teal)
    for time0,time1 in stats['wrap3']['handoff_s']:
        dr.rectangle([40+round(time0*1840/11.16),854,40+round(time1*1840/11.16),865],fill=gold)
    dr.line([1359,847,1359,871],fill=white,width=3)
    tick=40+round(k*1840/279)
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
    label(dr,970,907,'卷端张力',24,muted)
    label(dr,970,960,f"{z['tension'][j]:.2f} N",36,white,True)
    label(dr,1240,907,'无握持时长' if post else '本段绕带',24,muted)
    dur=max(0,k/25-stats['wrap3']['last_grip_s'])
    label(dr,1240,960,f"{dur:.2f} s" if post else f"{(z['phi'][j]-z['phi'][0])/(2*np.pi):.2f} 圈",36,white,True)
    both=np.min(z['fn'][j])>.8
    label(dr,1520,907,'操作阶段',24,muted)
    stage=('松手后观察' if dur>0 else '放置余卷') if post else ('双手交接' if both else ('右手持卷' if fn[0].sum()>fn[1].sum() else '左手持卷'))
    label(dr,1520,960,stage,36,gold if both else teal,True)
    desc='仿真中已虚拟裁断并移除多余布段。余卷放上支架，前臂上的布带靠层间自粘和摩擦保持贴合。' if post else '双手直接捏持绷带卷。指尖接触力调节握力，布带随放卷变形，金色区间表示双手共同抓持。'
    label(dr,40,1034,desc,22,muted)
    label(dr,1880,1034,'仿真数据  /  未经实机验证',22,muted,False,'rm')
    return img
def run(test=False,detail=False):
    name='Sharpa_cloth_detail' if detail else 'Human_G1_Sharpa_cloth'
    if not detail:
        video=ff.read_frames(str(out/'forearm_spiral_75s_83s.mp4'),pix_fmt='rgb24')
        meta=next(video)
        assert meta['fps']==25 and meta['size']==(1280,720)
    if not test:
        writer=ff.write_frames(str(folder/(name+'.mp4')),(1920,1080),fps=25,codec='libx264',macro_block_size=1,output_params=['-crf','16','-preset','fast','-movflags','+faststart','-threads','4'],ffmpeg_log_level='error')
        writer.send(None)
    with mj.Renderer(m,height=672,width=912,max_geom=3000) as r:
        for k in range(280):
            if not detail and k<200:
                src=Image.frombytes('RGB',(1280,720),next(video))
                a=src.crop((302,0,1279,720)).resize((912,672),Image.Resampling.LANCZOS)
            samples=(16,43,62,90,116,162,185,215,244,279)
            if test and k not in samples:continue
            if detail or k>=200:a=view(r,z,k*20,cams[4 if k>=200 else 2])
            b=view(r,z,k*20,cams[5 if k>=200 else 1 if detail else 0])
            img=canvas(k,a,b,detail)
            if k in samples:img.resize((1152,648)).save(folder/(name+str(k)+'.jpg'),quality=94)
            if not test:writer.send(img.tobytes())
    if not test:writer.close()
    if not detail:video.close()
if __name__=='__main__':run('--test' in sys.argv,'--detail' in sys.argv)

