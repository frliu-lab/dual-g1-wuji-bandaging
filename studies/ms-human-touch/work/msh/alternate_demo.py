"""Silent synchronized comparison of two verified, alternating hand transfers.

Only the viewpoints move independently of solver time. The force chart uses
the native-step extrema per pixel, including load reversals. The comparison
panel distinguishes instantaneous cone use from full-trial measurements.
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
from scipy.ndimage import gaussian_filter1d, maximum_filter1d

from demo import put, font, WHITE, MUTED, TEAL, BG, GRID, PANEL, GOLD
from lift_plan import BASE, HALF, RADIUS, CENTER
from lift_view import prepare
from transfer_demo import (MAIN, TOP, BACK, SIZE, SIM_HZ, FPS, BLUE, EVENTS,
                           _trace, _time_grid, _state, _render, _smooth, _plate,
                           _gap_label, _value, _verify, require)

DIR = BASE.parent/'alternate'
NAME = 'MS_Human_Alternate'
SECOND = ('return_start','regrip_start','reshift_start','rerelease_start',
          'rewithdraw_start','final_start')
COLORS = (TEAL, BLUE, GOLD)


def _record(path,hz,half):
    z = _trace(path,hz)
    t = z['t']
    with np.load(path,allow_pickle=False) as f:
        z.update({k:float(f[k]) for k in SECOND})
        ratio = f['cone_ratio']
    stages = [z[k] for k in EVENTS+SECOND]
    require(np.isfinite(stages).all() and np.all(np.diff(stages)>0) and stages[-1]<t[-1],
            'missing or nonchronological alternate transfer stage')
    require(ratio.shape==z['raw'].shape and np.isfinite(ratio).all() and ratio.min()>=0.,
            'invalid 6D contact cone record')
    # The recorded ratio already includes shear, spin and rolling terms.
    # A detached little finger has no defined friction-cone utilization.
    z['cone'] = np.where(z['raw'][:,0,4]>0.,ratio[:,0,4],np.nan)
    donor = z['raw'][:,1].max(1)>0.
    start = np.flatnonzero(donor & (t<z['return_start']))[-1]+1
    end = np.flatnonzero(donor & (t>=z['return_start']))[0]
    z['solo_peak'] = float(z['cone'][start:end].max())
    z['half'] = half
    q = z['q'][:,-4:]
    cosine = np.clip(abs(1.-2.*(q[:,1]**2+q[:,2]**2)/(q*q).sum(1)),0.,1.)
    extent = half*cosine + RADIUS*np.sqrt(1.-cosine**2)
    z['gap'] = 1000.*(z['q'][:,-5]-(CENTER[2]-RADIUS)-extent)
    # Accumulate all loaded surface motion per digit before taking the max.
    # _trace integrates from the first sample, including any release drag.
    z['max_slip'] = float(z['slip'][-1].max())
    right = (t>=z['solo_start']) & (t<z['return_start'])
    left = t>=z['final_start']
    require(right.any() and left.any(),'missing solo supports')
    z['solo_N'] = [z['support'][mask,j].mean() for j,mask in enumerate((right,left))]
    return z


def traces():
    doc = json.loads((DIR/'verified_alternate.json').read_text(encoding='utf-8'))
    require(not doc.get('failures') and sorted(r['hz'] for r in doc['trials'])==[2000,4000],
            'unverified trial pair')
    a = doc.get('assumptions',{})
    half = float(a.get('width_mm',2000.*HALF))/2000.
    require(np.isfinite(half) and half>.006 and
            np.isclose(a.get('roll_diameter_mm',2000.*RADIUS),2000.*RADIUS),
            'incompatible roll geometry')
    results = {}
    for row in doc['trials']:
        hz = row['hz']
        require(row['audit']['failures']==[], 'failed native audit')
        for hand in ('right','left'):
            span = row['audit'][hand]['free_span']
            require(max(span['peak_cone'])<=.95 and min(span['min_normal_N'])>=.05,
                    f'continuous {hand} support lacks grip or friction reserve')
        path = DIR/f'accepted_{hz}.npz'
        with path.open('rb') as fp:
            digest = hashlib.file_digest(fp,'sha256').hexdigest()
        require(row['failures']==[] and digest==row['events']['trace_sha256'],
                'unverified or modified recording at '+str(hz)+' Hz')
        results[hz] = _record(path,hz,half)
    end = min(z['t'][-1] for z in results.values())
    require(end>max(z['final_start'] for z in results.values()),'no common final hold')
    return results[4000],results[2000]


def _graphics(half):
    # This model supplies only geometry and lights. States and forces are
    # recorded values. Relocate the two decorative rims if the width changed.
    cfg = prepare()
    m,_,_,obj,_ = cfg
    old = m.geom_size[obj,1]
    if abs(old-half)>1.e-9:
        for k in np.flatnonzero(m.geom_bodyid==m.geom_bodyid[obj]):
            if k==obj:
                m.geom_size[k,1] = half
            elif abs(m.geom_pos[k,2])>0.:
                m.geom_pos[k,2] += np.sign(m.geom_pos[k,2])*(half-old)
            elif m.geom_type[k]==mj.mjtGeom.mjGEOM_BOX:
                m.geom_size[k,2] += half-old
    return cfg


def _phase(z,t):
    # Right and left always denote the actor's anatomical sides.
    for key,title,right,left in (
        ('grip','双手接近','接近','接近'),
        ('lift_start','建立握力','抓握','抓握'),
        ('hold_start','双手提卷','提起','提起'),
        ('shift_start','共同承重','承重','承重'),
        ('release_start','右手接管','接管','减载'),
        ('withdraw_start','左手松开','承重','松开'),
        ('solo_start','左手撤离','承重','撤离'),
        ('return_start','右手独持','独持','已撤离'),
        ('regrip_start','左手返回','承重','返回'),
        ('reshift_start','左手重新抓握','承重','抓握'),
        ('rerelease_start','左手接管','减载','接管'),
        ('rewithdraw_start','右手松开','松开','承重'),
        ('final_start','右手撤离','撤离','承重')):
        if t+1.e-9<z[key]:
            if key=='return_start':
                title += f"   {max(0.,t-z['solo_start']):.2f} s"
            return title,right,left
    return f"左手独持   {max(0.,t-z['final_start']):.2f} s",'已撤离','独持'


def _cameras(cfg,z,timeline,front):
    """Fit both hands and the complete cylinder, smoothing camera motion only."""
    m,d,ids,obj,_ = cfg
    ids = ids.ravel()
    # Use the two endpoints of every finger capsule and the two cylinder
    # caps. Radius expansion keeps the actual outside surfaces in frame.
    radii = np.r_[m.geom_size[ids,0],RADIUS]
    idx = np.r_[ids,obj]
    h = m.geom_size[idx,1]
    points = np.empty((len(timeline),2*len(idx),3))
    for i,t in enumerate(timeline):
        d.qpos[:] = z['q'][round(t*z['hz'])]
        mj.mj_fwdPosition(m,d)
        axis = d.geom_xmat[idx].reshape(-1,3,3)[:,:,2]*h[:,None]
        points[i] = np.vstack([d.geom_xpos[idx]+axis,d.geom_xpos[idx]-axis])
    r = np.tile(radii,2)[None,:,None]
    # Start close to the roll. Pan out to the left and right hand in turn.
    focus = .5*((points-r).min(1)+(points+r).max(1))
    focus[:,2] += .014
    focus = gaussian_filter1d(focus,.24*SIM_HZ,axis=0,mode='nearest')
    near = np.array([_smooth(t/z['lift_start']) for t in timeline])
    sweep = np.array([_smooth((t-z['hold_start'])/(timeline[-1]-z['hold_start']))
                      for t in timeline])
    az = 164.+12.*near+14.*sweep if front else -10.+17.*near-12.*sweep
    el = -16.+5.*near-3.*sweep if front else np.full_like(az,-11.)
    a,e = np.deg2rad(az),np.deg2rad(el)
    ca,sa,ce,se = np.cos(a),np.sin(a),np.cos(e),np.sin(e)
    axes = np.stack([np.stack([sa,-ca,np.zeros_like(sa)],1),
                     np.stack([-ca*se,-sa*se,ce],1),
                     np.stack([ca*ce,sa*ce,se],1)],2)
    projected = (points-focus[:,None,:])@axes
    fy = np.tan(np.deg2rad(m.vis.global_.fovy*.5))
    slopes = fy*np.array([.90*MAIN[2]/MAIN[3],.77 if front else .72])
    needed = ((np.abs(projected[:,:,:2])+r)/slopes+r-projected[:,:,2:]).max((1,2))
    # Look ahead to make room for the withdrawing hand before it moves.
    distance = gaussian_filter1d(maximum_filter1d(needed,17),.15*SIM_HZ,mode='nearest')
    distance = np.maximum(distance+.009,needed+.002)
    return list(zip(focus,az,el,distance))


def _curves(z,end):
    t = z['t']
    n = np.searchsorted(t,end+1.e-9)
    f = z['support'][:n]
    top = max(1.05,float(f.max()))+.055
    bottom = min(0.,float(f.min()))-.05
    x = np.rint(103+1115*t[:n]/end).astype(int)
    y = np.rint(868+115*(top-f)/(top-bottom)).astype(int)
    start = np.r_[0,1+np.flatnonzero(np.diff(x))]
    # Preserve both extrema inside each pixel. Instantaneous readouts
    # always use the native clock, independent of chart resolution.
    lines = []
    for j in range(3):
        points = []
        ticks = []
        for l,h in zip(start,np.r_[start[1:],n]):
            lo = l+np.argmin(f[l:h,j])
            hi = l+np.argmax(f[l:h,j])
            for k in sorted({lo,hi}):
                points.append((int(x[k]),int(y[k,j])))
                ticks.append(k)
        lines.append((points,np.asarray(ticks)))
    return top,bottom,lines


def _chart(p,z,i,end,curves):
    p.rounded_rectangle((32,802,1250,1029),14,PANEL)
    put(p,55,833,'竖直支撑力',25,WHITE,True)
    for j,(loc,txt,c) in enumerate(zip((328,612,898),('右手','左手','桌面'),COLORS)):
        p.rounded_rectangle((loc,829,loc+26,835),3,fill=c)
        put(p,loc+39,832,txt,22,c,True)
        put(p,loc+232,832,_value(z['support'][i,j]),24,c,True,'rm')
    hi,lo,lines = curves
    x = lambda a: round(103+1115*a/end)
    y = lambda b: round(868+115*(hi-b)/(hi-lo))
    p.rectangle((x(z['solo_start']),868,x(z['return_start']),983),fill='#113b3c')
    p.rectangle((x(z['final_start']),868,1218,983),fill='#1c3856')
    tick = .5 if hi-lo<2.65 else 1.
    for v in np.arange(np.ceil(lo/tick)*tick,hi,tick):
        p.line((103,y(v),1218,y(v)),GRID if v else '#466471',2)
        put(p,91,y(v),f'{v+0.:.1f}',17,MUTED,False,'rm')
    now = x(z['t'][i])
    for j in (2,1,0):
        pts,ticks = lines[j]
        p.line(pts,('#397269','#355979','#8b7356')[j],2)
        path = pts[:np.searchsorted(ticks,i)]+[(now,y(z['support'][i,j]))]
        if len(path)>1:
            p.line(path,COLORS[j],4 if j<2 else 2,joint='curve')
    p.line((now,868,now,983),WHITE,2)
    for j,c in enumerate(COLORS):
        yy = y(z['support'][i,j])
        p.ellipse((now-6,yy-6,now+6,yy+6),c,outline=BG,width=1)
    right = -1
    for a,txt,c in [(0.,'0 s',MUTED),(z['lift_start'],'提起',MUTED),
                    (z['shift_start'],'右手接管',TEAL),(z['solo_start'],'右手独持',TEAL),
                    (z['return_start'],'左手返回',MUTED),(z['reshift_start'],'左手接管',BLUE),
                    (z['final_start'],'左手独持',BLUE),(end,f'{end:.2f} s',MUTED)]:
        xx = x(a)
        half = font(18,False).getlength(txt)/2
        if xx-half>right+7:
            p.line((xx,984,xx,989),c,2)
            put(p,xx,1005,txt,18,c,False,'mm')
            right = xx+half


def _readings(p,trials,indices):
    p.rounded_rectangle((1268,802,1888,1029),14,PANEL)
    put(p,1290,834,'右小指摩擦利用率',22,WHITE,True)
    put(p,1862,834,'独持均力  /  最大滑移',20,MUTED,False,'rm')
    cols = (1330,1427,1522,1620,1719,1821)
    for x,txt,c in zip(cols,('步长','当前','独握峰值','右手 N','左手 N','单指 mm'),
                       (MUTED,WHITE,TEAL,TEAL,BLUE,MUTED)):
        put(p,x,878,txt,20,c,False,'mm')
    p.line((1294,899,1862,899),GRID,2)
    for j,(z,i) in enumerate(zip(trials,indices)):
        cone = z['cone'][i]
        val = '—' if np.isnan(cone) else f'{cone:.1%}'
        data = (f"{1000./z['hz']:.2f} ms",val,f"{z['solo_peak']:.1%}",f"{z['solo_N'][0]:.3f}",
                f"{z['solo_N'][1]:.3f}",f"{z['max_slip']:.2f}")
        for x,text,c in zip(cols,data,(MUTED,GOLD if cone>=.999999 else WHITE,TEAL,TEAL,BLUE,WHITE)):
            put(p,x,933+51*j,text,21,c,True,'mm')


def compose(k,times,renderer,cfg,trials,cameras,chart):
    t,end = times[k],times[-1]
    idx = [round(t*z['hz']) for z in trials]
    fine,coarse = trials
    _,d,_,_,opt = cfg
    frame = Image.new('RGB',SIZE,BG)
    p = ImageDraw.Draw(frame)
    title,right,left = _phase(fine,t)
    put(p,32,43,'MS-Human-700',37,WHITE,True)
    put(p,374,43,'双手提卷与交替独持',32,WHITE,True)
    put(p,767,44,'肌肉驱动    /    触觉反馈',22,MUTED)
    put(p,1494,44,title,28,BLUE if t>=fine['reshift_start'] else TEAL,True,'rm')
    put(p,1887,44,f'{t:.2f} / {end:.2f} s      0.5×',24,WHITE,False,'rm')
    _state(cfg,fine,idx[0])
    opt.geomgroup[4] = 1
    frame.paste(Image.fromarray(_render(renderer,d,opt,*cameras[0][k])),MAIN[:2])
    _state(cfg,coarse,idx[1])
    pose = _render(renderer,d,opt,[.17,0.,1.268],146,-12,1.30)
    frame.paste(Image.fromarray(pose[12:-12]).resize(TOP[2:],Image.Resampling.LANCZOS),TOP[:2])
    opt.geomgroup[4] = 0
    reverse = _render(renderer,d,opt,*cameras[1][k])
    frame.paste(Image.fromarray(reverse[12:-12]).resize(BACK[2:],Image.Resampling.LANCZOS),BACK[:2])
    _plate(p,51,106,'右手  ·  '+right,TEAL)
    _plate(p,1231,106,'左手  ·  '+left,BLUE,'right')
    _plate(p,640,106,'正面  /  0.25 ms',WHITE,'center')
    _plate(p,1284,103,'上身  /  0.50 ms',WHITE)
    _plate(p,1284,459,'拇指侧  /  0.50 ms',WHITE)
    _plate(p,51,728,'卷底净空   '+_gap_label(fine['gap'][idx[0]])+' mm',WHITE)
    _chart(p,fine,idx[0],end,chart)
    _readings(p,trials,idx)
    put(p,33,1053,'仿真   /   躯干固定，手臂力矩控制，手指肌肉驱动。指尖亮度表示模拟接触力。',19,MUTED)
    put(p,1887,1053,'曲线与阶段取自 0.25 ms 仿真    ·    小指未受载时不计利用率    ·    滑移从首次接触积分',
        19,MUTED,False,'rm')
    return frame


def main(preview=False):
    trials = traces()
    fine = trials[0]
    times = _time_grid(trials)
    cfg = _graphics(fine['half'])
    chart = _curves(fine,times[-1])
    cameras = [_cameras(cfg,z,times,j==0) for j,z in enumerate(trials)]
    with mj.Renderer(cfg[0],MAIN[3],MAIN[2],max_geom=6500) as renderer:
        def at(k):
            return compose(k,times,renderer,cfg,trials,cameras,chart)
        if preview:
            keys = ('lift_start','hold_start','withdraw_start','solo_start','regrip_start',
                    'reshift_start','rewithdraw_start','final_start')
            stamps = [0.]+[fine[k] for k in keys]+[times[-1]]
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
            still = int(np.argmin(abs(times-fine['final_start']-.12)))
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
