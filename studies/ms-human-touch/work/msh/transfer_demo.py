"""Render a silent, simulation-time aligned two-clock transfer study.

Render only the two recorded, independently verified solver clocks.
Use --preview for a contact sheet. No retiming between integrations.
"""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import imageio_ffmpeg as ff
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw
from demo import put, font, WHITE, MUTED, TEAL, BG, GRID, PANEL, GOLD
from transfer_plan import DIR
from lift_view import prepare, show
from lift_plan import CENTER, RADIUS, HALF

SIZE = (1920,1080)
NAME = 'MS_Human_Transfer'
SIM_HZ, FPS = 50,25
BLUE = '#82bfff'
MAIN = (32,88,1218,700)
TOP = (1268,88,620,344)
BACK = (1268,444,620,344)
EVENTS = ('lift_start','hold_start','shift_start','release_start','withdraw_start','solo_start')


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _trace(path, expected=None):
    with np.load(path,allow_pickle=False) as f:
        z = {key:f[key] for key in ('q','v','act','fb','raw','t','support','slip_speed')}
        z.update({key:float(f[key]) for key in EVENTS})
    t = z['t']
    n = len(t)
    require(n>2 and all(np.isfinite(v).all() for v in z.values()),'invalid recording')
    hz = int(round(1./(t[1]-t[0])))
    require(hz in (2000,4000) and (expected is None or expected==hz)
            and np.allclose(t,np.arange(n)/hz,atol=1.e-9,rtol=0.),'wrong solver clock')
    for k,shape in [('q',(91,)),('v',(90,)),('act',(162,)),('fb',(2,6)),('raw',(2,6)),
                    ('support',(3,)),('slip_speed',(2,6))]:
        require(z[k].shape==(n,*shape),'wrong '+k+' dimensions')
    events = np.array([z[k] for k in EVENTS])
    require(np.all(np.diff(events)>0) and 0.<events[0]<events[-1]<t[-1],'missing transfer stage')
    z['hz'] = hz
    norm = np.linalg.norm(z['q'][:,-4:],axis=1)
    require(abs(norm-1.).max()<1.e-6,'non-unit roll rotation')
    # Project the free cylinder onto the bench normal including rim tilt.
    quat = z['q'][:,-4:] / norm[:,None]
    cosine = np.clip(abs(1.-2.*(quat[:,1]**2+quat[:,2]**2)),0.,1.)
    extent = HALF*cosine+RADIUS*np.sqrt(np.maximum(0.,1.-cosine**2))
    z['gap'] = 1000.*(z['q'][:,-5]-(CENTER[2]-RADIUS)-extent)
    # Integral of maximum loaded contact speed per digit, not palm travel.
    slip = z.pop('slip_speed')[:,:,:5]
    require(slip.min()>=0.,'negative slip')
    z['slip'] = np.cumsum(slip,axis=0).max(axis=2)*(1000./hz)
    contact = np.flatnonzero((z['raw'][:,:,:5]>.05).all(axis=(1,2)))
    z['grip'] = t[contact[0]] if len(contact) else z['lift_start']
    return z


def traces():
    fine,coarse = (DIR/f'accepted_{hz}.npz' for hz in (4000,2000))
    checks=json.loads((DIR/'verified_transfer.json').read_text(encoding='utf-8'))
    require([r['hz'] for r in checks['trials']]==[2000,4000],'unverified solver clocks')
    for path,row in zip((coarse,fine),checks['trials']):
        require(not row['failures'] and hashlib.sha256(path.read_bytes()).hexdigest()==row['events']['trace_sha256'],
                'missing verification or modified trace')
    # Formal output always requires two independent physical clocks.
    a,b = _trace(fine,4000),_trace(coarse,2000)
    require(min(x['t'][-1]-x['solo_start'] for x in (a,b))>=3.-1.e-8,
            'missing full three-second hold')
    return a,b


def _smooth(x):
    t = min(1.,max(0.,x))
    return t*t*(3.-2.*t)


def _time_grid(trials):
    # End on the final common measured time. The last frame can represent
    # a partial 20 ms interval. No held or stretched simulation frames.
    end = min(z['t'][-1] for z in trials)
    count = int(np.floor(end*SIM_HZ+1.e-8))
    ts = np.arange(count+1)/SIM_HZ
    if end-ts[-1]>1.e-8:
        ts = np.r_[ts,end]
    return ts


def _phase(z,t):
    for key,txt in [('grip','双手接近'),('lift_start','确认指尖接触'),
                    ('hold_start','双手提起'),('shift_start','共同承重'),
                    ('release_start','右手接管'),('withdraw_start','左手松开'),
                    ('solo_start','左手撤离')]:
        if t+1.e-9<z[key]:
            return txt
    return f"撤离后独持   {max(0.,t-z['solo_start']):.2f} s"


def _plate(p,x,y,text,color,align='left'):
    w = int(font(21,True).getlength(text))+32
    if align=='right':
        x -= w
    elif align=='center':
        x -= w//2
    p.rounded_rectangle((x,y,x+w,y+40),10,'#102231')
    put(p,x+16,y+19,text,21,color,True)


def _gap_label(mm):
    return f'{mm:.1f}' if abs(mm)>=.05 else '0.0'


def _value(v):
    return f'{v:.3f} N' if abs(v)>=.0005 else '0.000 N'


def _chart(p,z,i,end):
    x0,x1,y0,y1 = 103,1218,868,983
    p.rounded_rectangle((32,802,1250,1029),14,PANEL)
    put(p,55,833,'竖直支撑力',25,WHITE,True)
    for j,(x,txt,color) in enumerate([(328,'右手',TEAL),(612,'左手',BLUE),(898,'桌面',GOLD)]):
        p.rounded_rectangle((x,829,x+26,835),3,fill=color)
        put(p,x+39,832,txt,22,color,True)
        put(p,x+232,832,_value(z['support'][i,j]),24,color,True,'rm')
    t=z['t'][i]
    # Plot signed vertical hand forces. A dimensioned zero line permits
    # support reversals during handover without drawing them as load.
    hi,lo=z['limits']
    x=lambda a: int(round(x0+(x1-x0)*a/end))
    y=lambda b: int(round(y0+(y1-y0)*(hi-b)/(hi-lo)))
    p.rectangle((x(z['shift_start']),y0,x(z['solo_start']),y1),fill='#203844')
    p.rectangle((x(z['solo_start']),y0,x1,y1),fill='#113b3c')
    for v in (0.,.5,1.):
        p.line((x0,y(v),x1,y(v)),GRID if v else '#466471',2)
        put(p,91,y(v),f'{v:.1f}',17,MUTED,False,'rm')
    for j,c in enumerate((TEAL,BLUE,GOLD)):
        points=z['curves'][j]
        p.line(points,('#397269','#355979','#8b7356')[j],2)
        last=(x(t),y(z['support'][i,j]))
        prefix=points[:int(np.searchsorted(z['curve_ticks'],i))]+[last]
        if len(prefix)>1:
            p.line(prefix,c,4 if j<2 else 2,joint='curve')
    xnow=x(t)
    p.line((xnow,y0,xnow,y1),WHITE,2)
    for j,c in enumerate((TEAL,BLUE,GOLD)):
        yy=y(z['support'][i,j])
        p.ellipse((xnow-6,yy-6,xnow+6,yy+6),c,outline=BG,width=1)
    markers = [(0.,'0 s'),(z['lift_start'],'提起'),(z['shift_start'],'接管'),
               (z['release_start'],'松手'),(z['withdraw_start'],'撤离'),
               (z['solo_start'],'独持'),(end,f'{end:.2f} s')]
    right = -1
    for a,txt in markers:
        xx=x(a)
        half=font(18,False).getlength(txt)/2
        if xx-half<=right+8:
            continue
        p.line((xx,y1+1,xx,y1+6),MUTED,1)
        put(p,xx,1005,txt,18,MUTED,False,'mm')
        right=xx+half


def _cache_curve(z,end):
    t=z['t']
    valid=t<=end+1.e-9
    f=z['support'][valid]
    high=max(1.1,float(f.max()))+.06
    low=min(0.,float(f.min()))-.04
    z['limits']=high,low
    # One point per 2 ms. No filter is applied to recorded forces.
    ticks=np.flatnonzero(valid)[::z['hz']//500]
    z['curve_ticks']=ticks
    u=103+1115*t[ticks]/end
    z['curves']=[list(map(tuple,np.rint(np.stack([u,868+115*(high-f[ticks,j])/(high-low)],1)).astype(int).tolist()))
                 for j in (0,1,2)]


def _readings(p,trials,idx):
    p.rounded_rectangle((1268,802,1888,1029),14,PANEL)
    put(p,1290,832,'卷底净空与单指累计滑移',24,WHITE,True)
    put(p,1860,832,'单位  mm',19,MUTED,False,'rm')
    cols=(1345,1488,1640,1794)
    for x,label,color in zip(cols,('步长','离台高度','右手最大','左手最大'),(MUTED,MUTED,TEAL,BLUE)):
        put(p,x,875,label,20,color,False,'mm')
    p.line((1294,898,1862,898),GRID,2)
    for j,(z,i) in enumerate(zip(trials,idx)):
        vals=(f"{1000./z['hz']:.2f} ms",_gap_label(z['gap'][i]),
              f"{z['slip'][i,0]:.2f}",f"{z['slip'][i,1]:.2f}")
        for x,val,c in zip(cols,vals,(MUTED,WHITE,TEAL,BLUE)):
            put(p,x,932+51*j,val,24,c,True,'mm')


def _state(cfg,z,i):
    show(*cfg,z,i)
    # Distinguish loaded tips of the releasing hand even in the reverse view.
    m,_,ids,_,_=cfg
    m.geom_rgba[cfg[3],:3]=[.88,.82,.68]
    load=np.sqrt(np.clip(z['fb'][i,1,:5]/2.,0.,1.))[:,None]
    m.geom_rgba[ids[1,2::3]] = np.array([.43,.69,.80,.40])+load*np.array([-.16,-.01,.20,.60])


def _render(renderer,d,opt,pos,az,el,dist):
    # Only the fixed torso is dimmed in the main view. An elbow behind
    # the close camera's focal plane must not disappear into the torso.
    cam=mj.MjvCamera()
    cam.type=mj.mjtCamera.mjCAMERA_FREE
    cam.lookat[:]=pos
    cam.azimuth,cam.elevation,cam.distance=az,el,dist
    renderer.update_scene(d,camera=cam,scene_option=opt)
    scene=renderer.scene
    m=d.model
    if dist<.75 and az>90:
        for g in scene.geoms[:scene.ngeom]:
            if (g.objtype==mj.mjtObj.mjOBJ_GEOM and g.type==mj.mjtGeom.mjGEOM_MESH and
                    m.body_weldid[m.geom_bodyid[g.objid]]==0):
                g.rgba[:3]=[.16,.23,.28]
                g.specular=0.
    light=scene.lights[1]
    light.type=mj.mjtLightType.mjLIGHT_SPOT
    light.pos[:]=[.76,-.24,1.96]
    light.dir[:]=np.array([-.35,.24,-.96])/np.linalg.norm([-.35,.24,-.96])
    light.diffuse[:]=[.50,.51,.51]
    light.cutoff=39.
    return renderer.render()


def compose(t,end,renderer,cfg,trials):
    idx=[min(int(round(t*z['hz'])),len(z['t'])-1) for z in trials]
    fine,coarse=trials
    m,d,ids,obj,opt=cfg
    frame=Image.new('RGB',SIZE,BG)
    p=ImageDraw.Draw(frame)
    put(p,32,43,'MS-Human-700',37,WHITE,True)
    put(p,374,43,'双手提卷与单手接管',32,WHITE,True)
    put(p,763,44,'肌肉驱动    /    触觉反馈    /    110 g',22,MUTED)
    put(p,1494,44,_phase(fine,t),28,TEAL,True,'rm')
    put(p,1887,44,f'{t:.2f} / {end:.2f} s      0.5×',24,WHITE,False,'rm')
    approach=_smooth((t-.12)/1.05)
    rise=_smooth((t-fine['lift_start'])/(fine['hold_start']-fine['lift_start']))
    away=_smooth((t-fine['withdraw_start']+.15)/(fine['solo_start']-fine['withdraw_start']+.24))
    final=_smooth((t-fine['solo_start'])/2.94)
    _state(cfg,fine,idx[0])
    opt.geomgroup[4]=1
    cam=([.405,.064*away-.008*final,1.061-.034*approach+.069*rise+.041*away],
         163+12*approach+7*rise+9*final,-15+6*rise-5*away-3*final,
         .333-.053*approach+.018*rise+.131*away-.013*final)
    frame.paste(Image.fromarray(_render(renderer,d,opt,*cam)),MAIN[:2])
    _state(cfg,coarse,idx[1])
    pose=_render(renderer,d,opt,[.17,0.,1.268],146,-12,1.30)
    frame.paste(Image.fromarray(pose[12:-12]).resize(TOP[2:],Image.Resampling.LANCZOS),TOP[:2])
    opt.geomgroup[4]=0
    reverse=_render(renderer,d,opt,
        [.403,.058*away,1.059-.036*approach+.069*rise+.041*away],-8+16*rise-12*final,-11,
        .328-.048*approach+.129*away)
    frame.paste(Image.fromarray(reverse[12:-12]).resize(BACK[2:],Image.Resampling.LANCZOS),BACK[:2])
    _plate(p,51,106,'右手  ·  接管',TEAL)
    _plate(p,1231,106,'左手  ·  已撤离' if t>=fine['solo_start'] else '左手  ·  撤离' if t>=fine['withdraw_start'] else '左手  ·  松开' if t>=fine['release_start'] else '左手  ·  协助',BLUE,'right')
    _plate(p,640,106,f"正面  /  {1000./fine['hz']:.2f} ms",WHITE,'center')
    _plate(p,1284,103,f"上身  /  {1000./coarse['hz']:.2f} ms",WHITE)
    _plate(p,1284,459,f"拇指侧  /  {1000./coarse['hz']:.2f} ms",WHITE)
    _chart(p,fine,idx[0],end)
    _readings(p,trials,idx)
    put(p,33,1053,'仿真   /   躯干固定，手臂力矩控制，手指肌肉驱动。指尖亮度表示模拟接触力。',19,MUTED)
    put(p,1887,1053,f"曲线与阶段采用 {1000./fine['hz']:.2f} ms 仿真    ·    滑移从首次接触开始积分",19,MUTED,False,'rm')
    return frame


def _verify(movie,count):
    stream=ff.read_frames(str(movie),pix_fmt='rgb24')
    seen=0
    try:
        meta=next(stream)
        require(meta['size']==SIZE and meta['fps']==FPS and abs(meta['duration']-count/FPS)<.02,
                'unexpected encoded size, duration or rate')
        reference=None
        for data in stream:
            rgb=np.frombuffer(data,dtype=np.uint8).reshape(SIZE[1],SIZE[0],3)
            for x,y,w,h in (MAIN,TOP,BACK):
                roi=rgb[y+61:y+h:4,x:x+w:4]
                require(roi.mean()>24 and roi.std()>10 and roi.max()>135,
                        f'blank camera at frame {seen}')
            if seen in (0,count//2):
                sample=rgb[160:772:5,50:1210:5].astype(float)
                if reference is not None:
                    require(np.mean(abs(sample-reference))>6.,'frozen close view')
                reference=sample
            seen+=1
    finally:
        stream.close()
    require(seen==count,'truncated video')
    print(meta['codec'],seen,'decoded frames',movie.stat().st_size,
          hashlib.sha256(movie.read_bytes()).hexdigest(),flush=True)


def sample_times(trials,end):
    z=trials[0]
    return [0.,z['lift_start']-.04,z['hold_start'],z['release_start'],
            z['withdraw_start']+.64*(z['solo_start']-z['withdraw_start']),end]


def main(preview=False):
    trials=traces()
    timeline=_time_grid(trials)
    end=timeline[-1]
    _cache_curve(trials[0],end)
    # prepare only supplies graphics and fixed model geometry. All q, v,
    # activation and tactile values below come from the selected recordings.
    cfg=prepare()
    with mj.Renderer(cfg[0],MAIN[3],MAIN[2],max_geom=6500) as renderer:
        def at(t):
            return compose(t,end,renderer,cfg,trials)
        if preview:
            shots=[np.asarray(at(t).resize((900,506),Image.Resampling.LANCZOS))
                   for t in sample_times(trials,end)]
            canvas=Image.fromarray(np.vstack([np.hstack(shots[j:j+2]) for j in (0,2,4)]))
            out=DIR/(NAME+'_preview.jpg')
            canvas.save(out,quality=94,subsampling=0)
            print(out.name)
            return
        with TemporaryDirectory(dir=DIR) as tmp:
            movie=Path(tmp)/(NAME+'.mp4')
            cover=movie.with_suffix('.jpg')
            still=int(np.argmin(abs(timeline-trials[0]['solo_start']-.12)))
            writer=ff.write_frames(str(movie),SIZE,fps=FPS,codec='libx264',pix_fmt_out='yuv420p',
                macro_block_size=1,quality=None,
                output_params=['-crf','16','-movflags','+faststart','-an'])
            next(writer)
            try:
                for k,t in enumerate(timeline):
                    frame=at(t)
                    if k==still:
                        frame.save(cover,quality=95,subsampling=0)
                    writer.send(frame.tobytes())
                    if k%50==0:
                        print(k,'/',len(timeline),flush=True)
            finally:
                writer.close()
            _verify(movie,len(timeline))
            movie.replace(DIR/movie.name)
            cover.replace(DIR/cover.name)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--preview',action='store_true')
    main(parser.parse_args().preview)
