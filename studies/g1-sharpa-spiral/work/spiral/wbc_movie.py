import sys
if '--nip' in sys.argv:
    import os
    from nip_release import load_pair
    verified=load_pair(sys.argv[sys.argv.index('--nip')+1])
    os.environ['NIP_VIEW_SUBDIVISIONS']=str(int(verified[2]['refine']))
elif '--feed' in sys.argv:
    from feed_release import load_pair
    verified=load_pair(sys.argv[sys.argv.index('--feed')+1])
from wbc_view import *
if '--feed' in sys.argv or '--nip' in sys.argv:
    work,stats,z=verified
else:
    stats=json.loads((work/'results.json').read_text())
    assert stats['pass']
    assert stats['nominal_sha256']==hashlib.sha256((work/'main.npz').read_bytes()).hexdigest()
    z=dict(np.load(work/'main.npz'))
from tool_audit import clearance
effort=z['dynamics'][:,13:16]
distance=clearance(z['tool'])
cams.extend([
 camera(147,-14,.50,home+upZ*.07),camera(135,-38,.48,[.34,-.19,.80]),
 camera(196,61,.49,[.30,-.062,.915]),camera(215,18,.37,[.317,-.035,.935]),
 camera(175,-11,1.03,[.30,0.,.993]),camera(171,82,.344,[.33,-.011,.96]),
 camera(167,36,.52,[.30,-.07,.925]),camera(147,11,.55,[.34,.04,.935]),
 camera(215,-35,.57,[.34,.12,.82]),camera(189,-66,.58,[.343,-.137,.775])])
cams.extend([camera(183,60,.34,[.32,-.089,.91]),camera(181,3,.41,[.36,-.16,.785]),camera(182,64,.43,[.35,.02,.945]),camera(194,79,.365,[.33,.0,.94])])
cams.extend([camera(227,-12,1.94,[.185,0,.68]),camera(129,-11,1.94,[.185,0,.68]),
             camera(171,3,.534,center),camera(188,-54,.555,center),camera(193,63,.526,center)])
def pair(k,detail):
    left=18 if k<140 or 340<=k<599 else 19
    return left,close_view(k)
def close_view(k):
    if k<90:return 4
    if k<140:return 16
    if k<340:
        if 188<=k<225 or 284<=k<327:return 22
        return 21
    if k<395:return 0
    if k<437:return 15
    if k<476:return 10
    if k<544:return 14
    if k<599:return 15
    if k<625:return 12
    if k<730:return 9
    return 17
def right_camera(k,detail):
    if 437<=k<476 or 544<=k<578:
        row=z['tool'][k*20]
        hand=row[:3]+row[3:12].reshape(3,3)@np.array([.048,-.072,0.])
        return camera(181,40,.32,hand)
    return cams[pair(k,detail)[1]]
def caption(k,detail):
    sim='全身动力学   /   仿真扩展段'
    below='下方剖视   /   隐藏桌面'
    if k<90:return '桌面取卷',sim,'左手抓握','绿色表示指腹受力','绷带卷直立在平桌上。左手三指合拢，提起绷带卷后转腕，对准裸前臂。'
    if k<140:return '带头定位',sim,'压敏带头',below,'左手用卷面将带头压在前臂下方，随后拉开展带。绿色细线标出带头。'
    if k<340:return ('全身动力学' if detail else '真人示范'),('足底接触   /   双臂力矩控制' if detail else '有来医生   ·   原片 01:15–01:23'),('双手近景' if detail else '机器人仿真'),('下方剖视   /   隐藏桌面' if close_view(k)==22 else '直接抓卷   /   双手交接'),'金色区间表示双手共同持卷。接带手持续受力后，另一只手松开。原片已有底层，仿真从裸前臂开始。'
    if k<395:return '留出裁切空间',sim,'左手保持张力','右手离卷','左手将余卷移开，露出带尾的裁切线。右手转向桌上的弹簧剪。'
    if 437<=k<476:return '提剪转腕',sim,'指腹与剪柄',below,'右手三指持续夹住剪柄。摩擦利用率显示当前三个接触点中最大的切向力需求占比。'
    if k<437:return '右手取剪',sim,'三指抓持','三指触觉反馈   /   500 Hz','右手拇指、食指与中指夹紧剪柄。指腹变绿表示接触受力，剪刀靠三指接触和摩擦离开桌面。'
    if k<544:return '左手持卷，右手裁切',sim,'剪刃与布带',below,'右手收紧剪柄。两刃依次剪开裁切线上的 11 列材料，蓝色细线标出断开的带尾。'
    if k<578:return '收回剪刀',sim,'三指持剪',below,'裁切完成。右手将剪刀移向桌面，左手稳住余卷。'
    if k<599:return '放回剪刀',sim,'右手松开','桌面侧视','右手将弹簧剪放回桌面，左手握着余卷转向桌面。'
    if k<625:return '放下余卷',sim,'左手松开','桌面近景','余卷落回平桌，左手松开。裁下的布带留在前臂上，末端尚未压实。'
    if k<730:return '右手压紧带尾',sim,'拇指沿蓝线抹压',below,'右拇指沿带尾横向抹压。指腹变绿表示接触布带，粘接点数由布层接触计算。'
    return '松手后观察',sim,'带尾贴合',below,'双手已离开布带。蓝线标出带尾，布层通过摩擦与自粘保持贴合。'
def canvas(k,a,b,detail):
    j=k*20
    t=k/25
    img=Image.new('RGB',(1920,1080),bg)
    dr=ImageDraw.Draw(img)
    dr.rectangle([40,35,47,83],fill=teal)
    label(dr,69,56,'前臂螺旋包扎',45,white,True)
    label(dr,378,59,'G1  ×  双 Sharpa     /     全身 WBC  +  触觉闭环',29,muted)
    fz=z['body_wrench'][j,:,2]
    label(dr,1124,60,f'足底支撑力    左 {fz[0]:.0f} N    右 {fz[1]:.0f} N',24,teal,True)
    label(dr,1880,58,f'{t:05.2f}  /  32.00 s',29,white,False,'rm')
    l0,l1,r0,r1,desc=caption(k,detail)
    label(dr,40,127,l0,32,white,True)
    label(dr,920,127,l1,24,muted,False,'rm')
    label(dr,968,127,r0,32,teal,True)
    label(dr,1880,127,r1,24,muted,False,'rm')
    img.paste(a,(40,163));img.paste(b,(968,163))
    dr.rectangle([40,857,1880,862],fill='#33465b')
    dr.rectangle([40,857,40+round(k*1840/799),862],fill=teal)
    for t0,t1 in stats['main']['overlaps_s']:
        dr.rectangle([40+round(t0*1840/31.96),854,40+round(t1*1840/31.96),865],fill=gold)
    for q in [90,140,340,395,476,544,625,730]:
        tick=40+round(q*1840/799)
        dr.line([tick,847,tick,871],fill=white,width=3)
    tick=40+round(k*1840/799)
    dr.ellipse([tick-9,851,tick+9,869],fill=white)
    fn=z['sense'][j].reshape(2,3)
    both=np.min(z['fn'][j])>.8
    right,title=fn[0],'右手  ·  持卷指腹力'
    if 340<=k<625:right,title=z['contact_log'][j,:3],'右手  ·  剪柄触觉反馈'
    if k>=625:right,title=[z['logkey'][j,1]],'右手  ·  带尾接触力'
    for x,v,name in [(40,right,title),(502,fn[1],'左手  ·  持卷指腹力')]:
        label(dr,x,907,name,24,muted)
        for ii,f in enumerate(v):
            px=x+130*ii
            label(dr,px,954,['拇','食','中'][ii],22,muted)
            label(dr,px+32,954,f'{f:.2f} N' if len(v)==1 else f'{f:.1f} N',22,white,True)
            dr.rectangle([px,981,px+107,988],fill='#33465b')
            if f>.03:dr.rectangle([px,981,px+int(min(1,f/(.3 if len(v)==1 else 7))*107),988],fill=teal)
    if k<90 or 599<=k<625:
        p,v='桌面支撑力',f"{z['rack'][j]:.2f} N"
        s,y='卷心离桌高度',f"{(z['x'][j,2]-.730)*1000:.0f} mm"
        stage='放回桌面' if k>=599 else '靠近绷带卷' if t<1.48 else '左手抓稳' if t<1.62 else '提卷转腕'
    elif k<140:
        load,n=z['press'][k*4]
        p,v='带头压紧力',f'{load:.2f} N'
        s,y='带头粘接点',f'{int(n)} / 11'
        stage='接近前臂' if n==0 else '压稳带头' if load>.01 else '展开布带'
    elif k<340:
        p,v='卷端张力',f"{z['tension'][j]:.2f} N"
        s,y='卷绕角度',f"{(z['phi'][j]-z['phi'][2800])/(2*np.pi):.2f} 圈"
        stage='双手交接' if both else ('右手持卷' if fn[0].sum()>fn[1].sum() else '左手持卷')
    elif k<599:
        bc=int(z['logkey'][j,2])
        p,v='剪刃夹角',f"{np.degrees(z['tool'][j,12]):.1f}°"
        s,y='已剪开列数',f'{bc} / 11'
        if k<430 or k>=596:
            s,y='剪刀桌面支撑力',f"{z['dynamics'][j,22]:.2f} N"
        if 430<=k<596:
            p,v='剪刃与前臂间距',f"{distance[j]:.1f} mm"
        if 430<=k<596 and not 507<=k<528:
            s,y='摩擦利用率',f"{z['dynamics'][j,50:53].max():.1%}"
        stage='右手取剪' if t<17.20 else '提起剪刀' if k<450 else '对齐裁切线' if t<20.48 else '剪断布带' if bc<11 else '裁断完成' if k<544 else '放回剪刀'
    else:
        dur=max(0,t-stats['main']['thumb_off_s'])
        p,v='末端粘接点',f"{(z['bonds'][k*4,55]>=0).sum()} / 11"
        s,y='双手松开后',f'{dur:.2f} s'
        stage='松手后观察' if dur>0 else '靠近带尾' if t<stats['main']['thumb_on_s'] else '拇指抹压'
    for x,title,value in [(970,p,v),(1240,s,y),(1520,'操作阶段',stage)]:
        label(dr,x,907,title,24,muted)
        label(dr,x,960,value,35,(gold if both else teal) if x==1520 else white,True)
    label(dr,40,1034,desc,22,muted)
    label(dr,1880,1034,'仿真数据  /  未经实机验证',22,muted,False,'rm')
    return img
def run(detail=False):
    name='Sharpa_WBC' if detail else 'Human_G1_Sharpa_WBC'
    if not detail:
        video=ff.read_frames(str(out/'forearm_spiral_75s_83s.mp4'),pix_fmt='rgb24')
        meta=next(video)
        assert meta['fps']==25 and meta['size']==(1280,720)
    writer=ff.write_frames(str(work/(name+'.mp4')),(1920,1080),fps=25,codec='libx264',macro_block_size=1,output_params=['-crf','16','-preset','fast','-movflags','+faststart','-threads','4'],ffmpeg_log_level='error')
    writer.send(None)
    with mj.Renderer(m,height=672,width=912,max_geom=3000) as r:
        for k in range(800):
            i,j=pair(k,detail)
            if not detail and 140<=k<340:
                src=Image.frombytes('RGB',(1280,720),next(video))
                a=src.crop((302,0,1279,720)).resize((912,672),Image.Resampling.LANCZOS)
            else:a=view(r,z,k*20,cams[i])
            b=view(r,z,k*20,right_camera(k,detail))
            img=canvas(k,a,b,detail)
            if k in [0,42,109,154,279,420,467,486,513,515,517,604,690,799]:img.resize((1152,648)).save(work/(name+str(k)+'.jpg'),quality=94)
            writer.send(img.tobytes())
    writer.close()
    if not detail:video.close()
if __name__=='__main__':run('--detail' in sys.argv)









