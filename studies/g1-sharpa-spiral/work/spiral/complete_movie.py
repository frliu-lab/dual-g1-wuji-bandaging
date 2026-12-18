from complete_view import *
stats=json.loads((dest/'results.json').read_text())
assert stats['pass']
assert stats['nominal_sha256']==hashlib.sha256((dest/'all.npz').read_bytes()).hexdigest()
z=dict(np.load(dest/'all.npz'))
cams.extend([camera(182,64,.43,[.35,.02,.945]),camera(149,-22,.357,panel(key)),camera(194,79,.365,[.33,.0,.94]),camera(136,8,.53,[.35,.02,.945]),camera(160,39,.40,[.32,-.02,.944])])
def pair(k,detail):
    if k<50:return 7,4
    if k<250:return 2,1 if detail else 0
    if k<298:return 5,6
    return 0,6
def caption(k,detail):
    if k<50:return '裸前臂起始','侧面  /  仿真扩展段','带头接触','下方视角','左手抬卷，将压敏带头压在前臂下方。接触确认后，左手拉开卷材。'
    if k<250:return ('正面近景' if detail else '真人示范'),('绿色表示指腹受力' if detail else '有来医生   ·   原片 01:15–01:23'),('侧面视角' if detail else '机器人仿真'),'直接抓卷   /   双手交接','金色区间表示双手共同持卷。原片从已有底层的阶段开始，仿真从裸前臂开始。'
    if k<298:return '右手按键','仿真扩展段','压紧与裁切','前臂下方  /  电动压切器','右手食指触发工作台压切器，左手持卷。压条受力并检测到裁切线后，刀头横向切断布带。'
    return '放下余卷','仿真扩展段','带尾贴合检查','下方视角   /   蓝线标记末端','裁断后两段布料分别运动。余卷由支架承接，前臂上的绷带靠层间自粘与摩擦保持。'
def canvas(k,a,b,detail):
    j=k*20
    t=k/25
    img=Image.new('RGB',(1920,1080),bg)
    dr=ImageDraw.Draw(img)
    dr.rectangle([40,35,47,83],fill=teal)
    label(dr,69,56,'前臂螺旋包扎',45,white,True)
    label(dr,386,59,'单台 G1  ×  双 Sharpa Wave',30,muted)
    label(dr,1880,58,f'{t:05.2f}  /  15.60 s    ·    {k+1:03d} / 390 帧',28,white,False,'rm')
    l0,l1,r0,r1,desc=caption(k,detail)
    label(dr,40,127,l0,32,white,True)
    label(dr,920,127,l1,24,muted,False,'rm')
    label(dr,968,127,r0,32,teal,True)
    label(dr,1880,127,r1,24,muted,False,'rm')
    img.paste(a,(40,163));img.paste(b,(968,163))
    dr.rectangle([40,857,1880,862],fill='#33465b')
    dr.rectangle([40,857,40+round(k*1840/389),862],fill=teal)
    for t0,t1 in stats['all']['overlaps_s']:
        dr.rectangle([40+round(t0*1840/15.56),854,40+round(t1*1840/15.56),865],fill=gold)
    for q in [50,250,298]:
        tick=40+round(q*1840/389)
        dr.line([tick,847,tick,871],fill=white,width=3)
    tick=40+round(k*1840/389)
    dr.ellipse([tick-9,851,tick+9,869],fill=white)
    fn=z['sense'][j].reshape(2,3)
    both=np.min(z['fn'][j])>.8
    for x,v,name in [(40,fn[0],'右手'),(502,fn[1],'左手')]:
        label(dr,x,907,name+'  ·  持卷指腹力',24,muted)
        for ii,f in enumerate(v):
            px=x+130*ii
            label(dr,px,954,['拇','食','中'][ii],22,muted)
            label(dr,px+32,954,f'{f:.1f} N',22,white,True)
            dr.rectangle([px,981,px+107,988],fill='#33465b')
            if f>.03:dr.rectangle([px,981,px+int(min(1,f/7)*107),988],fill=teal)
    if k<50:
        load,n=z['press'][k*4]
        p,v='带头压紧力',f'{load:.2f} N'
        s,y='带头粘接点',f'{int(n)} / 11'
        stage='接近前臂' if n==0 else '压稳带头' if load>.01 else '展开布带'
    elif k<250:
        p,v='卷端张力',f"{z['tension'][j]:.2f} N"
        s,y='卷绕角度',f"{(z['phi'][j]-z['phi'][1000])/(2*np.pi):.2f} 圈"
        stage='双手交接' if both else ('右手持卷' if fn[0].sum()>fn[1].sum() else '左手持卷')
    elif k<298:
        force,h,load,bx,u=z['logkey'][j]
        p,v='右食指按键力',f'{force:.2f} N'
        s,y='压条接触力',f'{load:.2f} N'
        stage='按键启动' if bx==0 and load<.1 else '压稳带尾' if bx==0 else '横向裁断' if bx<11 else '裁断完成'
    else:
        dur=max(0,t-stats['all']['last_pad_s'])
        p,v='末端粘接点',f"{(z['bonds'][k*4,52]>=0).sum()} / 11"
        s,y='双手松开后',f'{dur:.2f} s'
        stage='松手后观察' if dur>0 else '放置余卷'
    for x,title,value in [(970,p,v),(1240,s,y),(1520,'操作阶段',stage)]:
        label(dr,x,907,title,24,muted)
        label(dr,x,960,value,35,(gold if both else teal) if x==1520 else white,True)
    label(dr,40,1034,desc,22,muted)
    label(dr,1880,1034,'仿真数据  /  未经实机验证',22,muted,False,'rm')
    return img
def run(detail=False):
    name='Sharpa_complete' if detail else 'Human_G1_Sharpa_complete'
    if not detail:
        video=ff.read_frames(str(out/'forearm_spiral_75s_83s.mp4'),pix_fmt='rgb24')
        meta=next(video)
        assert meta['fps']==25 and meta['size']==(1280,720)
    writer=ff.write_frames(str(dest/(name+'.mp4')),(1920,1080),fps=25,codec='libx264',macro_block_size=1,output_params=['-crf','16','-preset','fast','-movflags','+faststart','-threads','4'],ffmpeg_log_level='error')
    writer.send(None)
    with mj.Renderer(m,height=672,width=912,max_geom=3000) as r:
        for k in range(390):
            i,j=pair(k,detail)
            if not detail and 50<=k<250:
                src=Image.frombytes('RGB',(1280,720),next(video))
                a=src.crop((302,0,1279,720)).resize((912,672),Image.Resampling.LANCZOS)
            else:a=view(r,z,k*20,cams[i])
            b=view(r,z,k*20,cams[j])
            img=canvas(k,a,b,detail)
            if k in [0,25,112,271,285,315,389]:img.resize((1152,648)).save(dest/(name+str(k)+'.jpg'),quality=94)
            writer.send(img.tobytes())
    writer.close()
    if not detail:video.close()
if __name__=='__main__':run('--detail' in sys.argv)

