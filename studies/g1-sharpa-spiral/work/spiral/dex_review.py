"""Paired, robot-only diagnostic movie. No human frames or audio are used."""
from dex_view import *
from scipy.ndimage import gaussian_filter1d
import hand_tool
import sys,json
def open_log(path):
    with np.load(path) as f:
        z={n:f[n] for n in ('q','t','body_q','logkey','sense','web','rows','axis','x','dynamics','tool','paid','floor_z','fn')}
    assert len(z['t'])==16001 and len(z['web'])==3201
    return z
def centers(z):
    c=[]
    for q,w in zip(z['body_q'][::20],z['q'][::20]):
        d.qpos[:]=q
        mj.mj_fwdPosition(m,d)
        c.append([*tips().mean(axis=1),d.xpos[68],d.xpos[38]])
    return gaussian_filter1d(np.array(c),2,axis=0)
def angles(k,z,P):
    a,b,p,q=P[k]
    x=z['x'][20*k];t=k/25.
    if t<3.56:return camera(146,-23,.384,.74*x+.26*b)
    if t<5.6:return camera(185,54,.474,.76*x+.24*b)
    if t<13.6:
        below=(7.44<=t<9.22 or 11.43<=t<13.6)
        return camera(184,56,.45,x) if below else camera(164,-33,.43,x)
    if t<15.60:return camera(192,27,.391,.80*x+.20*b)
    if t<17.39:return camera(183,-26,.397,.80*a+.20*p)
    if t<19.09:return camera(181,38,.34,.84*a+.16*p)
    if t<21.70:return camera(193,55,.48,.5*x+.5*a)
    if t<23.92:return camera(173,39,.38,.81*a+.19*p)
    if t<25.22:return camera(177,-25,.423,.69*a+.31*p)
    if t<28.96:return camera(169,77,.345,.78*a+.22*p)
    return camera(161,58,.411,.67*a+.33*p)
def motion_phase(t):
    return next(title for end,title in [
        (3.56,'左手预抓与提卷'),(5.6,'转腕并固定带头'),(13.6,'双手交接与绕带'),(15.6,'左手旋转让出布面'),
        (17.39,'右手靠近剪柄'),(19.09,'握剪并抬腕'),(21.7,'左手持卷，右手裁切'),(23.92,'右手放回剪刀'),
        (25.22,'松开剪柄'),(28.96,'拇指抹压带尾'),(33.,'撤手并放松手指')] if t<end)
def draw(k,z,imgs,gap,below):
    frame=Image.new('RGB',(1600,900),bg);dr=ImageDraw.Draw(frame)
    label(dr,34,49,'Sharpa 双手动作复查',37,white,True)
    label(dr,465,53,'G1    /    同机位仿真对照',24,muted)
    label(dr,1564,50,f'{k/25:05.2f}   /   32.00 s',26,white,False,'rm')
    label(dr,1224,50,'仰视剖面   ·   桌面隐藏' if below else '桌面可见',22,muted,False,'rm')
    for n,x in enumerate((34,808)):
        label(dr,x,111,['原轨迹','优化轨迹'][n],28,teal if n else muted,True)
        label(dr,x+758,111,'手指与布面穿插估计',21,muted,False,'rm')
        frame.paste(imgs[n],(x,145))
        val=gap[n,k]
        label(dr,x,751,'当前帧',22,muted)
        label(dr,x+106,751,f'{val:.2f} mm' if val>0 else '未检出',26,gold if val>0 else teal,True)
        for j in range(760):
            u=int(j/760*800);g=gap[n,u]
            dr.line((x+j,712,x+j,712-max(1,int(g*4.2))),fill=gold if g>0 else '#375060')
        u=x+int(759*k/799)
        dr.line((u,668,u,717),fill=white,width=3)
        if n:
            label(dr,x+758,751,motion_phase(k/25),24,white,True,'rm')
    dr.line((34,798,1566,798),fill='#324554',width=2)
    label(dr,34,848,'黄色表示采样布面进入手指网格。绿色指腹表示模拟受力，软接触球单独检查。',22,muted)
    label(dr,1566,848,'研究记录   /   未通过完整验收',22,gold,False,'rm')
    return frame
def measure(z):
    values=np.zeros(800)
    for k in range(800):
        j=20*k
        d.qpos[:]=z['body_q'][j]
        mj.mj_fwdPosition(m,d)
        for side in ('right','left'):
            for name,b,tag,p,n,g in hand_tool.closest(m,d,z['web'][j//5],z['rows'][j//5],z['logkey'][j,2],side,grid=10):
                values[k]=max(values[k],-g*1000)
    return values
def run(key='main',preview=False,measure_only=False):
    destination=work/(key+'_comparison') if '--tag' in sys.argv else work
    destination.mkdir(exist_ok=True)
    seq=[open_log(out/'fullbody'/'main.npz'),open_log(work/(key+'.npz'))]
    if not preview:
        gaps=[]
        for nm,z in zip(('original',key),seq):
            dest=work/(nm+'_web.json')
            p=(out/'fullbody'/'main.npz' if nm=='original' else work/(nm+'.npz'))
            sha=hashlib.sha256(p.read_bytes()).hexdigest()
            if not dest.is_file() or json.loads(dest.read_text())['sha256']!=sha:
                a=measure(z)
                dest.write_text(json.dumps(dict(sha256=sha,penetration_mm=a.tolist()),indent=2))
            a=np.array(json.loads(dest.read_text())['penetration_mm'])
            print(nm,'max',a.max(),'positive',(a>0).sum(),'over 1 mm',(a>1).sum(),'mean',a.mean(),flush=True)
            gaps.append(a)
        if measure_only:return
        gaps=np.array(gaps)
        writer=ff.write_frames(str(destination/'hand_review.mp4'),(1600,900),fps=25,codec='libx264',macro_block_size=1,output_params=['-crf','18','-preset','fast','-movflags','+faststart','-threads','4'],ffmpeg_log_level='error')
        writer.send(None)
    P=centers(seq[1])
    mont=Image.new('RGB',(4*316,4*214))
    sample=[30,84,121,157,197,258,304,365,415,450,512,581,612,663,693,776]
    with mj.Renderer(m,height=514,width=758,max_geom=3000) as r:
        for k in (sample if preview else range(800)):
            cam=angles(k,seq[1],P)
            if preview:
                i=sample.index(k)
                im=view(r,seq[1],20*k,cam)
                mont.paste(im.resize((316,214)),(i%4*316,i//4*214))
                continue
            frames=[view(r,z,20*k,cam,i==0) for i,z in enumerate(seq)]
            img=draw(k,seq[1],frames,gaps,cam.elevation>=22)
            if k in sample:img.save(destination/f'review_{k}.jpg',quality=94)
            writer.send(img.tobytes())
    if preview:mont.save(work/'test_angle.jpg',quality=93)
    else:
        writer.close()
        (destination/'video_source.json').write_text(json.dumps(dict(
            name=key,sha256=hashlib.sha256((work/(key+'.npz')).read_bytes()).hexdigest(),
            original=hashlib.sha256((out/'fullbody'/'main.npz').read_bytes()).hexdigest()),indent=2))
if __name__=='__main__':run(sys.argv[1],'--preview' in sys.argv,'--measure' in sys.argv)
