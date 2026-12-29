"""Three-camera playback of two independently checked handoff simulations.

Every loaded step contributes to the right little finger's full-trial time at
the friction limit. The highlighted windows measure lift and left recontact.
Neither the simulation clock nor the contact signals are warped for playback.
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

from alternate_demo import _record, _graphics, _phase, _cameras, SECOND
from demo import put, font, WHITE, MUTED, TEAL, BG, GRID, PANEL, GOLD
from lift_plan import BASE, HALF, RADIUS
from transfer_demo import (MAIN, TOP, BACK, SIZE, FPS, BLUE, EVENTS, _time_grid,
                           _state, _render, _plate, _gap_label, _value, _verify, require)

DIR = BASE.parent/'shared'
NAME = 'MS_Human_Shared'
SATURATION = 1.-1.e-6
LINE = '#ffd184'
RED = '#ff9487'
# Previous alternate_check recordings. Native steps at or above SATURATION
# with positive R5 load, including the very first and last contact samples.
# SHA-256 prefixes in verified_alternate.json: e37e39da5689, ad962c2e009a.
PREVIOUS_STEPS = {4000:17944, 2000:9269}


def _measure(z):
    t, cone = z['t'], z['cone']
    returning = (t>=z['return_start']) & (z['raw'][:,1].max(1)>0.)
    require(returning.any(), 'missing left recontact')
    z['windows'] = {
        'lift': (z['lift_start'],z['hold_start']),
        'receive': (float(t[np.flatnonzero(returning)[0]]),z['reshift_start']+.2)}
    z['peaks'] = {}
    for key,(a,b) in z['windows'].items():
        mask = (t>=a-1.e-9) & (t<b-1.e-9) & np.isfinite(cone)
        require(mask.any(), 'no loaded right little finger in '+key)
        z['peaks'][key] = float(cone[mask].max())
    # Keep full resolution. A 0.25 ms saturation pulse can lie between two
    # display frames, so neither the chart nor the CSV may subsample this sum.
    z['sat_steps'] = np.cumsum(cone>=SATURATION)
    return z


def traces():
    doc = json.loads((DIR/'verified_shared.json').read_text(encoding='utf-8'))
    require(doc.get('failures')==[] and sorted(r['hz'] for r in doc['trials'])==[2000,4000],
            'missing validated simulation pair')
    a = doc.get('assumptions',{})
    half = float(a.get('width_mm',2000.*HALF))/2000.
    require(np.isfinite(half) and half>.006 and
            np.isclose(a.get('roll_diameter_mm',2000.*RADIUS),2000.*RADIUS),
            'incompatible roll geometry')
    checked = {}
    for row in doc['trials']:
        hz = row['hz']
        require(row['failures']==[] and row['audit']['failures']==[],
                'failed native audit at '+str(hz)+' Hz')
        path = DIR/f'accepted_{hz}.npz'
        with path.open('rb') as fp:
            digest = hashlib.file_digest(fp,'sha256').hexdigest()
        require(digest==row['events']['trace_sha256'], 'recording changed after audit')
        checked[hz] = _measure(_record(path,hz,half))
    end = min(z['t'][-1] for z in checked.values())
    require(end>max(z['final_start'] for z in checked.values()),'missing common final hold')
    return checked[4000],checked[2000]


def _x(t,end):
    return np.rint(122+1094*t/end).astype(int)


def _y(ratio):
    return np.rint(980-109*ratio).astype(int)


def _segments(z,end):
    """Conserve minima and maxima in each pixel. Never bridge a contact gap."""
    t, cone = z['t'], z['cone']
    n = np.searchsorted(t,end+1.e-9)
    valid = np.isfinite(cone[:n])
    edges = np.flatnonzero(np.diff(np.r_[False,valid,False]))
    x = _x(t[:n],end)
    result = []
    for start,stop in edges.reshape(-1,2):
        groups = np.r_[start,start+1+np.flatnonzero(np.diff(x[start:stop])),stop]
        indices = []
        for a,b in zip(groups[:-1],groups[1:]):
            lo = a+np.argmin(cone[a:b])
            hi = a+np.argmax(cone[a:b])
            indices.extend(sorted({lo,hi}))
        ticks = np.unique(np.r_[start,indices,stop-1])
        points = np.column_stack((x[ticks],_y(cone[ticks]))).tolist()
        result.append((ticks,list(map(tuple,points))))
    return result


def _percent(value):
    if not np.isfinite(value):
        return '—'
    if value>=SATURATION:
        return '100%'
    # A displayed 100% should mean a saturated step.
    return '<100%' if value>=.9995 else f'{value:.1%}'


def _chart(p,z,i,end,segments):
    p.rounded_rectangle((32,802,1250,1029),14,PANEL)
    ratio = z['cone'][i]
    t = z['t'][i]
    put(p,54,834,'右小指摩擦利用率',25,WHITE,True)
    put(p,289,833,_percent(ratio),28,RED if ratio>=SATURATION else LINE,True)
    put(p,511,834,'右小指法向力',21,MUTED)
    put(p,671,833,_value(z['raw'][i,0,4]),23,WHITE,True)
    put(p,958,834,'桌面支撑力',21,MUTED)
    put(p,1219,833,_value(z['support'][i,2]),23,GOLD,True,'rm')
    for (a,b),shade in zip(z['windows'].values(),('#124846','#1a4067')):
        p.rectangle((int(_x(a,end)),867,int(_x(b,end)),983),shade)
    for v in (0.,.5,1.):
        yy = int(_y(v))
        color = RED if v==1. else MUTED
        p.line((122,yy,1216,yy),'#925452' if v==1. else GRID,2)
        put(p,105,yy,f'{v:.0%}',18,color,False,'rm')
    now = int(_x(t,end))
    for ticks,points in segments:
        if len(points)>1:
            p.line(points,'#967f5e',2)
        else:
            xx,yy = points[0]
            p.ellipse((xx-1,yy-1,xx+1,yy+1),'#967f5e')
        if i<ticks[0]:
            continue
        path = points[:np.searchsorted(ticks,i,side='right')]
        if i<ticks[-1]:
            path.append((now,int(_y(ratio))))
        if len(path)>1:
            p.line(path,LINE,3,joint='curve')
        else:
            xx,yy = path[0]
            p.ellipse((xx-1,yy-1,xx+1,yy+1),LINE)
    p.line((now,863,now,985),WHITE,2)
    if np.isfinite(ratio):
        yy = int(_y(ratio))
        p.ellipse((now-6,yy-6,now+6,yy+6),RED if ratio>=SATURATION else LINE,outline=BG,width=1)
    last_edge = 0.
    for when,txt,c in [(0.,'0 s',MUTED),(np.mean(z['windows']['lift']),'提卷',TEAL),
                       (.5*(z['shift_start']+z['release_start']),'右手接管',MUTED),
                       (z['solo_start'],'右手独握',MUTED),
                       (np.mean(z['windows']['receive']),'左手回接',BLUE),
                       (z['rerelease_start'],'右手松开',MUTED),
                       (z['final_start'],'左手独握',MUTED),(end,f'{end:.2f} s',MUTED)]:
        xx = int(_x(when,end))
        half = font(18,False).getlength(txt)/2
        if xx-half>last_edge+7:
            put(p,xx,1004,txt,18,c,False,'mm')
            last_edge = xx+half


def _readings(p,trials):
    p.rounded_rectangle((1268,802,1888,1029),14,PANEL)
    put(p,1290,833,'右小指峰值与饱和时长',23,WHITE,True)
    put(p,1865,833,'全程最大单指滑移',19,MUTED,False,'rm')
    cols = (1340,1459,1570,1689,1812)
    for x,txt,c in zip(cols,('步长','提卷','左手回接','累计饱和','滑移'),
                       (MUTED,TEAL,BLUE,WHITE,MUTED)):
        put(p,x,877,txt,20,c,False,'mm')
    p.line((1292,896,1864,896),GRID,2)
    for j,z in enumerate(trials):
        ms = int(z['sat_steps'][-1])*1000./z['hz']
        data = (f"{1000./z['hz']:.2f} ms",_percent(z['peaks']['lift']),
                _percent(z['peaks']['receive']),f"{ms:g} ms",f"{z['max_slip']:.2f} mm")
        for x,txt,c in zip(cols,data,(MUTED,TEAL,BLUE,WHITE,WHITE)):
            put(p,x,918+39*j,txt,21,c,True,'mm')
    prior = '  /  '.join(f"{PREVIOUS_STEPS[z['hz']]*1000./z['hz']:g}" for z in trials)
    put(p,1578,1001,f'上一版两段峰值均为 100%    ·    饱和 {prior} ms',18,MUTED,False,'mm')


def _marker(p,renderer,cfg):
    """Project the R5 distal collision capsule in the actual close-view camera."""
    m,d,ids,_,_ = cfg
    g = ids[0,-1]
    a,b = renderer.scene.camera
    rel = d.geom_xpos[g]-.5*(a.pos+b.pos)
    scale = MAIN[3]*a.frustum_near / ((a.frustum_top-a.frustum_bottom)*(a.forward@rel))
    x = round(MAIN[0]+MAIN[2]*.5+scale*(np.cross(a.forward,a.up)@rel))
    y = round(MAIN[1]+MAIN[3]*.5-scale*(a.up@rel))
    r = round(scale*m.geom_size[g,0])+6
    if x-r<185 or y+r>677:
        return
    a = x-r-44
    b = y+43
    trace = [(x-r,y),(a,b),(a-20,b)]
    p.line(trace,BG,5,joint='curve')
    p.line(trace,LINE,2,joint='curve')
    p.ellipse((x-r,y-r,x+r,y+r),outline=BG,width=4)
    p.ellipse((x-r-1,y-r-1,x+r+1,y+r+1),outline=LINE,width=3)
    _plate(p,a-18,b-20,'右小指',LINE,'right')


def compose(k,times,renderer,cfg,trials,cameras,segments):
    t,end = times[k],times[-1]
    i,j = [int(round(t*z['hz'])) for z in trials]
    fine,coarse = trials
    _,d,_,_,opt = cfg
    frame = Image.new('RGB',SIZE,BG)
    p = ImageDraw.Draw(frame)
    title,right,left = _phase(fine,t)
    put(p,32,43,'MS-Human-700',37,WHITE,True)
    put(p,374,43,'双手提卷与交替接管',32,WHITE,True)
    put(p,767,44,'肌肉驱动    /    触觉反馈',22,MUTED)
    put(p,1494,44,title,28,BLUE if t>=fine['return_start'] else TEAL,True,'rm')
    put(p,1887,44,f'{t:.2f} / {end:.2f} s      0.5×',24,WHITE,False,'rm')
    _state(cfg,fine,i)
    opt.geomgroup[4] = 1
    frame.paste(Image.fromarray(_render(renderer,d,opt,*cameras[0][k])),MAIN[:2])
    # This locates the digit, not contact. A bouncing edge contact must
    # change only the measurements, never flash the callout on and off.
    if t<fine['rewithdraw_start']:
        _marker(p,renderer,cfg)
    _state(cfg,coarse,j)
    pose = _render(renderer,d,opt,[.17,0.,1.268],146,-12,1.30)
    frame.paste(Image.fromarray(pose[12:-12]).resize(TOP[2:],Image.Resampling.LANCZOS),TOP[:2])
    opt.geomgroup[4] = 0
    reverse = _render(renderer,d,opt,*cameras[1][k])
    frame.paste(Image.fromarray(reverse[12:-12]).resize(BACK[2:],Image.Resampling.LANCZOS),BACK[:2])
    _plate(p,51,106,'右手  ·  '+right+'    支撑力 '+_value(fine['support'][i,0]),TEAL)
    _plate(p,1231,106,'左手  ·  '+left+'    支撑力 '+_value(fine['support'][i,1]),BLUE,'right')
    _plate(p,640,106,'正面  /  0.25 ms',WHITE,'center')
    _plate(p,1284,103,'上身  /  0.50 ms',WHITE)
    _plate(p,1284,459,'拇指侧  /  0.50 ms',WHITE)
    _plate(p,51,728,'卷底净空   '+_gap_label(fine['gap'][i])+' mm',WHITE)
    _chart(p,fine,i,end,segments)
    _readings(p,trials)
    put(p,33,1053,'仿真   /   躯干固定，手臂力矩控制，手指肌肉驱动。指尖亮度表示模拟接触力。',19,MUTED)
    put(p,1887,1053,'阶段与曲线取自 0.25 ms 仿真    ·    无接触时曲线留空    ·    饱和时长包含初触和松手',
        19,MUTED,False,'rm')
    return frame


def main(preview=False):
    trials = traces()
    fine = trials[0]
    times = _time_grid(trials)
    cfg = _graphics(fine['half'])
    chart = _segments(fine,times[-1])
    cameras = [_cameras(cfg,z,times,j==0) for j,z in enumerate(trials)]
    with mj.Renderer(cfg[0],MAIN[3],MAIN[2],max_geom=6500) as renderer:
        def at(k):
            return compose(k,times,renderer,cfg,trials,cameras,chart)
        if preview:
            stamps = [0.,fine['lift_start'],np.mean(fine['windows']['lift']),fine['shift_start'],
                      fine['solo_start'],fine['return_start'],np.mean(fine['windows']['receive']),
                      fine['rerelease_start'],fine['rewithdraw_start'],times[-1]]
            shots = [np.asarray(at(np.argmin(abs(times-t))).resize((864,486),Image.Resampling.LANCZOS))
                     for t in stamps]
            out = DIR/(NAME+'_preview.jpg')
            Image.fromarray(np.vstack([np.hstack(shots[i:i+2]) for i in range(0,len(shots),2)])).save(
                out,quality=94,subsampling=0)
            print(out.name)
            return
        with TemporaryDirectory(dir=DIR) as tmp:
            movie = Path(tmp)/(NAME+'.mp4')
            cover = movie.with_suffix('.jpg')
            still = int(np.argmin(abs(times-np.mean(fine['windows']['receive']))))
            writer = ff.write_frames(str(movie),SIZE,fps=FPS,codec='libx264',pix_fmt_out='yuv420p',
                macro_block_size=1,quality=None,
                output_params=['-crf','16','-movflags','+faststart','-an'])
            next(writer)
            try:
                for k in range(len(times)):
                    frame = at(k)
                    if k==still:
                        frame.save(cover,quality=95,subsampling=0)
                    writer.send(frame.tobytes())
                    if k%50==0:
                        print(k,'/',len(times),flush=True)
            finally:
                writer.close()
            _verify(movie,len(times))
            movie.replace(DIR/movie.name)
            cover.replace(DIR/cover.name)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--preview',action='store_true')
    main(parser.parse_args().preview)
