"""Three synchronized views of a verified MS-Human-700 roll handoff.

At most one sample per camera frame is shown in the hand views. The friction
graphs also preserve the extrema between frames. The table uses cold-replay
metrics, including both normal and tiny positive-load edge contacts.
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

from alternate_demo import _record, _graphics, _phase, _cameras
from demo import put, WHITE, MUTED, TEAL, BG, GRID, PANEL
from lift_plan import BASE, HALF, RADIUS
from soft_audit import failures as soft_failures
from shared_demo import _measure, _marker, _percent, SATURATION, LINE, RED
from transfer_demo import (MAIN, TOP, BACK, SIZE, FPS, BLUE, _time_grid,
                           _state, _render, _plate, _gap_label, _value, _verify, require)

DIR = BASE.parent/'soft'
NAME = 'MS_Human_Soft'


def _read(path,hz,half,audit):
    z = _measure(_record(path,hz,half))
    t,cone = z['t'],z['cone']
    require(audit['steps']==len(t),'wrong audit length')
    # Show force build-up from the first touching digit. Waiting until all
    # ten fingers are loaded would hide the soft closing phase.
    z['grip'] = t[np.flatnonzero(z['raw'][:,:,:5].max((1,2))>0.)[0]]
    with np.load(path,allow_pickle=False) as f:
        z['index_slip'] = np.cumsum(f['slip_speed'][:,0,1])*(1000./hz)
    # Unloading includes the first 200 ms of the reverse transfer, which
    # also belong to the legacy receive window. Do not sum window counts.
    z['windows'].update(closing=(0.,z['lift_start']),
                        unloading=(z['reshift_start'],t[-1]+1./hz))
    report = audit['soft']
    z['current'],z['prior'] = report['current'],report['baseline']
    require(report['hz']==hz and report['logged_saturated_steps']==z['sat_steps'][-1],
            'wrong clock or logged exposure')
    require(abs(z['current']['right_index_slip_mm']-z['index_slip'][-1])<.001,
            'index slip mismatch')
    for key,(a,b) in z['windows'].items():
        i = np.flatnonzero((t>=a-1.e-9)&(t<b-1.e-9)&np.isfinite(cone))
        require(i.size and abs(z['current']['r5'][key]['peak_cone']-cone[i].max())<=.001,
                f'inconsistent {key} exposure')
    return z


def traces():
    doc = json.loads((DIR/'verified_soft.json').read_text(encoding='utf-8-sig'))
    require(doc['failures']==[] and sorted(r['hz'] for r in doc['trials'])==[2000,4000],
            'missing validated pair')
    a = doc['assumptions']
    half = float(a.get('width_mm',2000.*HALF))/2000.
    require(np.isfinite(half) and half>.006 and
            np.isclose(a.get('roll_diameter_mm',2000.*RADIUS),2000.*RADIUS),
            'incompatible roll geometry')
    checked = {}
    for row in doc['trials']:
        hz = row['hz']
        audit = row['audit']
        require(row['failures']==[] and audit['failures']==[] and
                audit['soft'].get('failures',[])==[],f'failed audit at {hz} Hz')
        soft = audit['soft']
        require(not soft_failures(soft['current'],soft['baseline']),
                f'failed soft comparison at {hz} Hz')
        path = DIR/f'accepted_{hz}.npz'
        with path.open('rb') as fp:
            digest = hashlib.file_digest(fp,'sha256').hexdigest()
        require(digest==row['events']['trace_sha256'],'recording changed after audit')
        checked[hz] = _read(path,hz,half,audit)
    require(min(z['t'][-1] for z in checked.values())>
            max(z['final_start'] for z in checked.values()),'missing common final hold')
    return checked[4000],checked[2000]


def timeline(trials):
    # When verification finds slightly different event times, keep the
    # complete longer run, and label the shorter view's final sample.
    return _time_grid([max(trials,key=lambda z:z['t'][-1])])


def step_at(z,t):
    return min(round(t*z['hz']),len(z['t'])-1)


def _curves(z):
    """Retain per-pixel minima/maxima, splitting at every contact gap."""
    t,cone = z['t'],z['cone']
    windows = [(0.,t[-1])]
    for key in ('closing','unloading'):
        a,b = z['windows'][key]
        hit = np.flatnonzero((t>=a-1.e-9)&(t<b-1.e-9)&np.isfinite(cone))
        windows.append((max(a,t[hit[0]]-.025),min(b-1./z['hz'],t[hit[-1]]+.025)))
    panels = []
    for (a,b),(x0,x1,txt,color) in zip(windows,(
            (122,607,'全程',LINE),(651,916,'合拢',TEAL),(959,1223,'卸力',BLUE))):
        valid = (t>=a-1.e-9)&(t<=b+1.e-9)&np.isfinite(cone)
        x = np.rint(x0+(x1-x0)*(t-a)/(b-a)).astype(int)
        lines = []
        for start,stop in np.flatnonzero(np.diff(np.r_[False,valid,False])).reshape(-1,2):
            edges = np.r_[start,start+1+np.flatnonzero(np.diff(x[start:stop])),stop]
            ticks = [start,stop-1]
            for lo,hi in zip(edges,edges[1:]):
                ticks.extend((lo+np.argmin(cone[lo:hi]),lo+np.argmax(cone[lo:hi])))
            ticks = np.unique(ticks)
            xy = np.column_stack((x[ticks],np.rint(980-109*cone[ticks]).astype(int)))
            lines.append((ticks,list(map(tuple,xy.tolist()))))
        panels.append((x0,x1,a,b,txt,color,lines))
    return panels


def _chart(p,z,i,panels):
    p.rounded_rectangle((32,802,1250,1029),14,PANEL)
    ratio,t = z['cone'][i],z['t'][i]
    put(p,54,834,'右小指摩擦利用率',25,WHITE,True)
    put(p,289,833,_percent(ratio),28,RED if ratio>=SATURATION else LINE,True)
    put(p,465,834,'右小指法向力',21,MUTED)
    put(p,625,833,_value(z['raw'][i,0,4]),23,WHITE,True)
    put(p,870,834,'右食指累计滑移',21,MUTED)
    put(p,1219,833,f"{z['index_slip'][i]:.3f} mm",23,WHITE,True,'rm')
    for x0,x1,a,b,txt,color,lines in panels:
        active = a-1.e-9<=t<=b+1.e-9
        x = round(x0+(x1-x0)*(t-a)/(b-a))
        y = round(980-109*ratio) if np.isfinite(ratio) else None
        for v in (0.,.5,1.):
            yy = round(980-109*v)
            p.line((x0,yy,x1,yy),'#925452' if v==1. else GRID,2)
            if txt=='全程':
                put(p,105,yy,f'{v:.0%}',18,RED if v==1. else MUTED,False,'rm')
        for ticks,points in lines:
            if len(points)>1:
                p.line(points,'#536877',2)
            else:
                p.point(points[0],'#536877')
            path = points[:np.searchsorted(ticks,i,side='right')]
            if ticks[0]<=i<ticks[-1]:
                path.append((x,y))
            if len(path)>1:
                p.line(path,color,3,joint='curve')
            elif path:
                p.point(path[0],color)
        if active:
            p.line((x,865,x,985),WHITE,2)
            if y is not None:
                p.ellipse((x-6,y-6,x+6,y+6),RED if ratio>=SATURATION else color,
                          outline=BG,width=1)
        put(p,(x0+x1)//2,1004,f'{txt}    {a:.2f} – {b:.2f} s',18,color,True,'mm')


def _readings(p,trials):
    p.rounded_rectangle((1268,802,1888,1029),14,PANEL)
    put(p,1290,833,'右小指峰值与总饱和时长',23,WHITE,True)
    put(p,1865,833,'右食指累计滑移',19,MUTED,False,'rm')
    cols = (1340,1459,1570,1689,1812)
    for x,txt,c in zip(cols,('步长','合拢','卸力','饱和','滑移'),
                       (MUTED,TEAL,BLUE,WHITE,MUTED)):
        put(p,x,877,txt,20,c,False,'mm')
    p.line((1292,896,1864,896),GRID,2)
    jerk = []
    for j,z in enumerate(trials):
        r5 = z['current']['r5']
        data = (f"{1000./z['hz']:.2f} ms",_percent(r5['closing']['peak_cone']),
                _percent(r5['unloading']['peak_cone']),f"{r5['whole']['duration_ms']:g} ms",
                f"{z['current']['right_index_slip_mm']:.2f} mm")
        for x,txt,c in zip(cols,data,(MUTED,TEAL,BLUE,WHITE,WHITE)):
            put(p,x,918+39*j,txt,21,c,True,'mm')
        jerk.append(' → '.join(f"{z[key]['motion']['whole']['both']['rms_jerk_rad_s3']:.2f}"
                               for key in ('prior','current')))
    put(p,1578,1001,'双手加加速度 RMS    '+ '   /   '.join(jerk)+'   rad/s³',18,MUTED,False,'mm')


def compose(k,times,renderer,cfg,trials,cameras,segments):
    t,end = times[k],times[-1]
    i,j = [step_at(z,t) for z in trials]
    fine,coarse = trials
    _,d,_,_,opt = cfg
    frame = Image.new('RGB',SIZE,BG)
    p = ImageDraw.Draw(frame)
    title,right,left = _phase(fine,fine['t'][i])
    put(p,32,43,'MS-Human-700',37,WHITE,True)
    put(p,374,43,'双手抓卷与交替接管',32,WHITE,True)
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
    ftag,ctag = ['  ·  末帧' if t>z['t'][-1]+1.e-9 else '' for z in trials]
    _plate(p,640,106,'正面  /  0.25 ms'+ftag,WHITE,'center')
    _plate(p,1284,103,'上身  /  0.50 ms'+ctag,WHITE)
    _plate(p,1284,459,'拇指侧  /  0.50 ms'+ctag,WHITE)
    _plate(p,51,728,'卷底净空   '+_gap_label(fine['gap'][i])+' mm',WHITE)
    _plate(p,1231,728,'桌面支撑力   '+_value(fine['support'][i,2]),WHITE,'right')
    _chart(p,fine,i,segments)
    _readings(p,trials)
    put(p,33,1053,'仿真   /   躯干固定，手臂力矩控制，手指肌肉驱动。指尖亮度表示模拟接触力。',19,MUTED)
    put(p,1887,1053,'曲线取自 0.25 ms 仿真，无接触时留空。RMS 按表中步长顺序比较上一版与本版。',
        19,MUTED,False,'rm')
    return frame


def main(preview=False):
    trials = traces()
    fine = trials[0]
    times = timeline(trials)
    cfg = _graphics(fine['half'])
    chart = _curves(fine)
    cameras = [_cameras(cfg,z,np.minimum(times,z['t'][-1]),j==0) for j,z in enumerate(trials)]
    with mj.Renderer(cfg[0],MAIN[3],MAIN[2],max_geom=6500) as renderer:
        def at(k):
            return compose(k,times,renderer,cfg,trials,cameras,chart)
        if preview:
            stamps = [0.,np.mean(chart[1][2:4]),np.mean(fine['windows']['lift']),
                      fine['shift_start'],fine['solo_start'],fine['return_start'],
                      np.mean(fine['windows']['receive']),np.mean(chart[2][2:4]),
                      fine['rewithdraw_start'],times[-1]]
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
