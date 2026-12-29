"""Render the verified 4 kHz trial and compare its force error with its paired run."""
from functools import lru_cache
import json
import argparse
import os
import numpy as np
from PIL import Image, ImageFont, ImageDraw
import imageio_ffmpeg as ff
import mujoco as mj
from benchmark import digest
from view_grip import prepare, show, render, OUT

W,H=1920,1080
INTEGRATION=4000
FPS=25
STRIDE=80
BG='#0c1924'
PANEL='#142735'
WHITE='#eff8fc'
MUTED='#adbfcc'
GRID='#2a4152'
TEAL='#55ead2'
GOLD='#ffbd76'
FONT=os.getenv('MSH_FONT','C:/Windows/Fonts/msyh.ttc')
BOLD=os.getenv('MSH_BOLD','C:/Windows/Fonts/msyhbd.ttc')

@lru_cache(None)
def font(size,bold):
    return ImageFont.truetype(BOLD if bold else FONT,size)

def put(p,x,y,s,size=24,color=WHITE,b=False,align='lm'):
    p.text((x,y),s,font=font(size,b),anchor=align,fill=color)

def load():
    doc=json.loads((OUT/'results.json').read_text())
    assert digest(OUT/'reference.npz')==doc['reference']
    runs={r['run']:r for r in doc['runs']}
    curves=[]
    scores=[]
    for name in ['grip_4000_12_off','grip_4000_12_touch']:
        path=OUT/(name+'.npz')
        assert digest(path)==runs[name]['sha256']
        with np.load(path,allow_pickle=False) as f:
            z={k:f[k] for k in ('q','act','v','fb','raw','target','levels','load')}
        scores.append(runs[name]['hold_rms_N'])
        err=z['raw'][:,:,:5]-z['target']
        curves.append(np.sqrt(np.mean(err.reshape(-1,STRIDE*10)**2,axis=1)))
    assert len(curves[0])==len(curves[1])==270 and np.max(curves)<.55
    return z,np.array(curves),scores

def chart(curves,scores):
    frame=Image.new('RGB',(W,H),BG)
    p=ImageDraw.Draw(frame)
    put(p,40,50,'MS-Human-700',39,WHITE,True)
    put(p,400,50,'双手触觉反馈实验',35,WHITE,True)
    put(p,764,52,'精细操作版  /  双侧肌肉扩展',23,MUTED)
    for x,width in [(36,660),(712,496),(1224,660)]:
        p.rounded_rectangle((x,99,x+width,721),16,PANEL)
    for x,name in [(36,'右手'),(1224,'左手')]:
        put(p,x+22,128,name,27,WHITE,True)
        put(p,x+638,128,'各指法向力  /  N',21,MUTED,False,'rm')
    put(p,960,128,'双侧测力台',25,WHITE,True,'mm')
    p.rounded_rectangle((36,741,1884,1013),16,PANEL)
    put(p,60,777,'十指握力误差',26,WHITE,True)
    put(p,248,778,'均方根  /  每 20 ms',20,MUTED)
    for x,s,c in [(566,'开启触觉',TEAL),(768,'关闭触觉',GOLD)]:
        p.line((x,779,x+42,779),c,width=5)
        put(p,x+55,777,s,22,c)
    put(p,1445,777,'深色区为测力柱加载阶段',20,MUTED,False,'rm')
    p.rectangle((px(2),806,px(3.40),962),'#0d1e2b')
    for r in (0.,.25,.5):
        y=py(r)
        p.line((140,y,1443,y),GRID,2)
        put(p,127,y,f'{r:.2f}',18,MUTED,False,'rm')
    put(p,71,825,'N',18,MUTED,False,'mm')
    for t in [0,1,2,3,4,5.4]:
        x=px(t)
        put(p,x,985,str(t)+' s',18,MUTED,False,'mm')
    for f,c in zip(curves,[GOLD,TEAL]):
        p.line([(px((i+.5)*.02),py(v)) for i,v in enumerate(f)],c,4,joint='curve')
    p.line((1482,765,1482,988),GRID,2)
    put(p,1518,786,'稳握误差   1.50–3.94 s',23,WHITE,True)
    for i,(s,score,c) in enumerate(zip(['关闭触觉','开启触觉'],scores,[GOLD,TEAL])):
        put(p,1518,844+49*i,s,22,MUTED)
        put(p,1841,844+49*i,f'{score:.4f} N',27,c,True,'rm')
    put(p,1518,964,f'误差下降  {100*(1-scores[1]/scores[0]):.1f}%',31,TEAL,True)
    put(p,42,1045,'MuJoCo 仿真   /   躯干固定，双臂支撑至手腕   /   手指由肌肉驱动   /   指尖青色表示该指的受力强度',21,MUTED)
    put(p,1878,1045,'步长 0.25 ms    ·    控制频率 250 Hz',21,MUTED,False,'rm')
    return frame

def px(t):
    return round(140+1303*t/5.4)

def py(f):
    return round(962-f*275)

def phase(t):
    for end,s in [(.2,'准备'),(.90,'双手合拢'),(1.5,'建立握力'),(2,'稳握'),(3.12,'抵抗扰动'),(3.4,'逐步卸载'),(3.95,'恢复稳握'),(5.1,'双手松开')]:
        if t<end:return s
    return '已松开'

def frame_at(i,r,cfg,z,curves,canvas):
    m,d,ids,obj,opt=cfg
    k=i*STRIDE
    t=k/INTEGRATION
    image=canvas.copy()
    p=ImageDraw.Draw(image)
    put(p,1435,50,phase(t),29,TEAL,True,'rm')
    put(p,1876,50,f'仿真时间   {t:.2f} / 5.40 s     0.5×',25,WHITE,False,'rm')
    show(m,d,ids,obj,opt,z,k)
    for h,x in [(0,36),(1,1224)]:
        opt.geomgroup[4]=0
        # Move across the thumb side during the hold, keeping the trial time unchanged.
        arc=.5-.5*np.cos(np.pi*np.clip((t-1.1)/2.25,0.,1.))
        back=.5-.5*np.cos(np.pi*np.clip((t-3.35)/1.75,0.,1.))
        az,el=(166+13*arc,-16) if h==0 else (156-91*arc+52*back,-16+10*arc)
        cam=([.31,.286*(2*h-1),.982],az,el,.251)
        img=render(r,d,opt,*cam)
        image.paste(Image.fromarray(img),(x,155))
        for j,name in enumerate(['拇指','食指','中指','环指','小指']):
            cx=x+74+128*j
            f=z['fb'][k,h,j]
            put(p,cx,631,name,21,MUTED,False,'mm')
            put(p,cx,667,f'{f:.2f}',26,TEAL if f>=.05 else WHITE,True,'mm')
            p.rounded_rectangle((cx-47,693,cx+47,701),4,GRID)
            if f>.05:
                p.rounded_rectangle((cx-47,693,cx-47+round(94*min(f/3,1)),701),4,TEAL)
    opt.geomgroup[4]=1
    img=render(r,d,opt,[.15,0,1.19],178,-12,1.50)
    image.paste(Image.fromarray(img[:,82:578]),(712,155))
    f=z['load'][k]
    put(p,960,638,'测力柱外载荷（沿各自滑轨）',21,MUTED,False,'mm')
    put(p,960,683,f'右  {f:+.1f} N       左  {-f if f else 0:+.1f} N',26,GOLD if f else WHITE,True,'mm')
    x=px(t)
    p.line((x,806,x,963),WHITE,2)
    for v,c in zip(curves[:,i],[GOLD,TEAL]):
        y=py(v)
        p.ellipse((x-7,y-7,x+7,y+7),fill=c,outline=BG,width=2)
    return image

def main(preview=False):
    z,curves,scores=load()
    cfg=prepare()
    canvas=chart(curves,scores)
    movie=OUT/'MS_Human_Touch.mp4'
    with mj.Renderer(cfg[0],450,660,max_geom=6500) as renderer:
        def frame(i):return frame_at(i,renderer,cfg,z,curves,canvas)
        frame(130).save(OUT/'MS_Human_Touch.jpg',quality=94,subsampling=0)
        if preview:
            frame(0).resize((960,540)).save(OUT/'open.jpg',quality=94)
            return
        writer=ff.write_frames(str(movie),(W,H),fps=FPS,codec='libx264',pix_fmt_out='yuv420p',
             macro_block_size=1,quality=None,output_params=['-crf','17','-movflags','+faststart'])
        next(writer)
        try:
            for i in range(curves.shape[1]):
                writer.send(frame(i).tobytes())
        finally:writer.close()
    stream=ff.read_frames(str(movie),pix_fmt='rgb24')
    meta=next(stream)
    assert meta['size']==(W,H) and meta['fps']==FPS
    count=0
    for b in stream:
        rgb=np.frombuffer(b,dtype=np.uint8).reshape(H,W,3)
        for x in (36,712,1224):
            roi=rgb[155:605:4,x:x+496:4]
            assert roi.mean()>25 and roi.std()>12 and np.max(roi)>160
        count+=1
    assert count==270
    print('H264',count,'frames',movie.stat().st_size,'bytes',digest(movie))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--preview',action='store_true')
    main(p.parse_args().preview)
