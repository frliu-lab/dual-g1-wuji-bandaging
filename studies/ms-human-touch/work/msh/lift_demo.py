"""Paired 0.25 ms and 0.50 ms simulations, sampled on a common clock."""
import argparse
import json
from PIL import Image, ImageDraw
import imageio_ffmpeg as ff
import mujoco as mj
import numpy as np
from demo import put,TEAL,GOLD,MUTED,BG,WHITE,GRID,PANEL
from lift_view import prepare,show,render,BASE
from lift_check import digest
from lift_plan import CENTER,HALF,RADIUS
from muscle import smooth

BASE_NAME='MS_Human_Free_Roll'
FINE='#61ebce'
BLUE='#7ebeff'
WIDTH,HEIGHT=1920,1080

def traces():
    doc=json.loads((BASE/'verified_lift.json').read_text())
    if doc['design_sha256']!=digest(BASE/'design.npz'):
        raise RuntimeError('stale grasp plan')
    pairs=[]
    for r in doc['runs'][:2]:
        path=BASE/r['path']
        if digest(path)!=r['sha256'] or r['failures'] or not r['pi_enabled']:
            raise RuntimeError('requires the verified closed-loop traces')
        with np.load(path) as f:
            z={k:f[k] for k in ['q','v','act','fb','t','support']}
        q=z['q'][:,-4:]
        tilt=np.abs(1.-2.*(q[:,1]**2+q[:,2]**2))
        z['gap']=1000.*(z['q'][:,-5]-CENTER[2]+RADIUS*(1.-np.sqrt(1.-tilt**2))-HALF*tilt)
        pairs.append(z)
    np.testing.assert_allclose(pairs[0]['t'],pairs[1]['t'][::2],rtol=0.,atol=1.e-10)
    return pairs,doc['runs'][:2]

def phase(t,r):
    if t<.16:return '预备'
    if t<1.04:return '双手接近'
    if t<1.55:return '手指合拢'
    if t<r['lift_start_s']:return '确认十指接触'
    if t<r['hold_start_s']:return '协同提起'
    return f"稳定悬持   {t-r['hold_start_s']:.2f} s"

def plate(p,x,y,text,w,col=WHITE):
    p.rounded_rectangle((x,y,x+w,y+40),9,fill='#102231')
    put(p,x+14,y+19,text,21,col,True)

def scope(p,z,i):
    put(p,60,836,'卷底离台高度',25,WHITE,True)
    val=z['gap'][i]
    put(p,596,833,f'{max(0.,val):.2f} mm',31,FINE,True,'rm')
    x=lambda t:round(106+483*t/z['t'][-1])
    y=lambda h:round(980-1.31*h)
    for h in [0,40,80]:
        p.line((104,y(h),590,y(h)),GRID,2)
        put(p,93,y(h),str(h),17,MUTED,False,'rm')
    u=np.arange(0,len(z['t']),40)
    p.line([(x(z['t'][k]),y(z['gap'][k])) for k in u], '#4c6b7c',4)
    prev=u[u<i].tolist()+[i]
    if len(prev)>1:p.line([(x(z['t'][k]),y(z['gap'][k])) for k in prev],FINE,4)
    u,v=x(z['t'][i]),y(val)
    p.ellipse((u-7,v-7,u+7,v+7),FINE)
    for t in [0,2,4,z['t'][-1]]:
        put(p,x(t),1006,f'{t:.0f} s',17,MUTED,False,'mm')

def loads(p,z,i):
    put(p,668,836,'竖直接触力',25,WHITE,True)
    put(p,1200,837,'卷重 1.079 N',20,MUTED,False,'rm')
    for j,(name,color) in enumerate([('右手',FINE),('左手',BLUE),('桌面',GOLD)]):
        y=889+47*j
        f=z['support'][i,j]
        put(p,668,y,name,22,WHITE)
        put(p,1200,y,f'{f:+.3f} N' if f<-.0005 else f'{abs(f):.3f} N',22,color,True,'rm')
        p.rounded_rectangle((749,y-6,1049,y+6),5,GRID)
        a,b=sorted((791,791+round(161*f)))
        if b-a>=1:p.rounded_rectangle((a,y-6,b,y+6),min((b-a)//2,5),color)
        p.line((791,y-10,791,y+10),MUTED,2)

def summary(p,recs):
    put(p,1270,836,'双步长验收',25,WHITE,True)
    put(p,1858,836,'连续悬持 3.00 s',21,MUTED,False,'rm')
    for x,txt in zip([1320,1484,1640,1797],['步长','最小净空','卷心漂移','最大累计滑移']):
        put(p,x,883,txt,20,MUTED,False,'mm')
    for i,r in enumerate(recs):
        for x,txt in zip([1320,1484,1640,1797],[f"{r['dt_s']*1000:.2f} ms",f"{r['min_clearance_mm']:.2f}",
                f"{r['hold_drift_mm']:.3f}",f"{np.max(r['total_surface_slip_mm']):.2f}"]):
            put(p,x,930+47*i,txt,24,BLUE if i==0 else FINE,True,'mm')

def compose(k,renderer,cfg,trials,recs):
    # Both cameras on the right use the coarse simulation, never the fine qpos.
    i=min(k*40,len(trials[0]['t'])-1)
    t=trials[0]['t'][i]
    m,d,ids,obj,opt=cfg
    frame=Image.new('RGB',(WIDTH,HEIGHT),BG)
    p=ImageDraw.Draw(frame)
    put(p,35,46,'MS-Human-700',37,WHITE,True)
    put(p,391,45,'双手抓取绷带卷',33,WHITE,True)
    put(p,700,46,'自由刚体    /    触觉闭环',22,MUTED)
    put(p,1490,45,phase(t,recs[0]),27,FINE,True,'rm')
    put(p,1880,45,f'{t:.2f} / 5.97 s      0.5×',24,WHITE,False,'rm')
    show(*cfg,trials[1],2*i)
    opt.geomgroup[4]=1
    arc=smooth((t-3.)/2.94)
    rise=smooth((t-1.82)/1.15)
    approach=smooth((t-.16)/.90)
    cam=([.404,0,1.077-.044*approach+.054*rise],148+22*smooth(t/1.8)+44*arc,
             -12+4*rise-10*arc,.318-.058*approach+.033*rise-.008*arc)
    frame.paste(Image.fromarray(render(renderer,d,opt,*cam)),(32,90))
    show(*cfg,trials[0],i)
    opt.geomgroup[4]=1
    pose=render(renderer,d,opt,[.17,0.,1.283],142,-12,1.265)
    frame.paste(Image.fromarray(pose).resize((620,344),Image.Resampling.LANCZOS),(1268,90))
    opt.geomgroup[4]=0
    reverse=render(renderer,d,opt,[.404,0,1.063-.038*approach+.058*rise],-6-10*arc,-11,.30-.042*approach)
    frame.paste(Image.fromarray(reverse).resize((620,344),Image.Resampling.LANCZOS),(1268,446))
    plate(p,52,109,'抓握近景     0.25 ms',218,FINE)
    plate(p,1283,104,'上身     0.50 ms',174,BLUE)
    plate(p,1283,461,'拇指侧     0.50 ms',197,BLUE)
    for x,x1 in [(32,622),(640,1250),(1268,1888)]:
        p.rounded_rectangle((x,805,x1,1029),14,fill=PANEL)
    scope(p,trials[1],2*i)
    loads(p,trials[1],2*i)
    summary(p,recs)
    put(p,34,1053,'仿真条件   /   躯干固定，双臂关节力矩控制，手指肌肉驱动    ·    青色指尖表示受力    ·    左下曲线和支撑力采用 0.25 ms 步长',19,MUTED)
    put(p,1881,1053,'验收表中距离单位为 mm',19,MUTED,False,'rm')
    return frame

def main(preview):
    trials,recs=traces()
    cfg=prepare()
    with mj.Renderer(cfg[0],700,1218,max_geom=6500) as renderer:
        def at(k):return compose(k,renderer,cfg,trials,recs)
        if preview:
            shots=[np.asarray(at(k).resize((768,432))) for k in (0,82,130,168,228,299)]
            Image.fromarray(np.vstack([np.hstack(shots[k:k+2]) for k in (0,2,4)])).save(BASE/'preview.jpg',quality=94)
            return
        movie=BASE/(BASE_NAME+'.mp4')
        writer=ff.write_frames(str(movie),(WIDTH,HEIGHT),fps=25,codec='libx264',pix_fmt_out='yuv420p',
                macro_block_size=1,quality=None,output_params=['-crf','16','-movflags','+faststart'])
        next(writer)
        try:
            for k in range(300):
                im=at(k)
                if k==216:im.save(BASE/(BASE_NAME+'.jpg'),quality=94,subsampling=0)
                writer.send(im.tobytes())
        finally:writer.close()
    stream=ff.read_frames(str(movie),pix_fmt='rgb24')
    meta=next(stream)
    assert meta['size']==(WIDTH,HEIGHT) and meta['fps']==25 and meta['duration']==12.
    count=0
    prior=None
    for b in stream:
        rgb=np.frombuffer(b,dtype=np.uint8).reshape(HEIGHT,WIDTH,3)
        for x,y,w,h in [(32,90,1218,700),(1268,90,620,344),(1268,446,620,344)]:
            roi=rgb[y+58:y+h:4,x:x+w:4]
            assert roi.mean()>25 and roi.std()>11 and np.max(roi)>150
        if count==78:prior=rgb[180:730:4,80:1200:4].astype(float)
        if count==158:assert np.mean(abs(prior-rgb[180:730:4,80:1200:4]))>12.
        count+=1
    assert count==300
    print(meta['codec'],count,'valid frames',movie.stat().st_size,digest(movie))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--preview',action='store_true')
    main(p.parse_args().preview)
