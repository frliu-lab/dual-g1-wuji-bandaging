"""Render a verified pair of MS-Human-700 roll handoffs against the soft baseline.

The two clocks share a physical timeline. Display bands and exposure counts
include every positive-force contact step, including events shorter than a
single camera frame or a single horizontal pixel.
"""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import imageio_ffmpeg as ff
import mujoco as mj
import numpy as np
from alternate_demo import _cameras, _graphics, _phase
from balance_audit import DIGITS, LIMITS, SIDES, compare
from demo import BG, GRID, MUTED, PANEL, TEAL, WHITE, font, put
from lift_plan import BASE, HALF, RADIUS
from PIL import Image, ImageDraw
from shared_demo import LINE, RED, SATURATION, _marker, _percent
from soft_audit import failures as soft_failures
from soft_demo import _read, step_at, timeline
from transfer_demo import (
    BACK,
    BLUE,
    MAIN,
    SIM_HZ,
    SIZE,
    TOP,
    _gap_label,
    _plate,
    _render,
    _state,
    _value,
    require,
)

DIR = BASE.parent/'balance'
PREVIOUS = BASE.parent/'soft'
NAME = 'MS_Human_Balance'
NAMES = ('拇指','食指','中指','无名指','小指')
COLORS = (TEAL,BLUE)
BAND_WIDTH = 345


def _digits(raw,ratio):
    """A finger with multiple patches uses the largest recorded 6-D ratio."""
    require(raw.shape==ratio.shape and raw.ndim==3 and raw.shape[1:]==(2,6),
            'invalid contact record')
    require(np.isfinite(raw).all() and np.isfinite(ratio).all() and raw.min()>=0.
            and ratio.min()>=0. and ratio.max()<=1.+LIMITS['cone_tolerance'],'invalid contact value')
    force = raw[:,:,:5]
    use = ratio[:,:,:5]
    live = force>0.
    require(not np.any((~live)&(use>0.)),'friction ratio without normal force')
    sat = live & (use>=SATURATION)
    return dict(live=live, usage=np.where(live,use,np.nan),
                saturated=sat, counts=sat.sum(axis=0))


def _validated(folder,name):
    doc = json.loads((folder/f'verified_{name}.json').read_text(encoding='utf-8-sig'))
    require(doc['failures']==[] and sorted(r['hz'] for r in doc['trials'])==[2000,4000],
            f'missing verified {name} recordings')
    require(doc['limits']['saturated_at']==SATURATION==LIMITS['saturated_at'] and
            doc['limits']['velocity_filter_sigma_s']==LIMITS['velocity_filter_sigma_s'],
            'incompatible saturation or jerk definition')
    a = doc['assumptions']
    half = float(a.get('width_mm',2000.*HALF))/2000.
    require(np.isfinite(half) and half>.006 and
            np.isclose(a.get('roll_diameter_mm',2000.*RADIUS),2000.*RADIUS),
            'incompatible roll geometry')
    checked = {}
    for row in doc['trials']:
        hz, audit = row['hz'], row['audit']
        require(row['failures']==[] and audit['failures']==[] and
                audit['soft'].get('failures',[])==[],f'failed {name} audit at {hz} Hz')
        soft = audit['soft']
        require(soft['hz']==hz and not soft_failures(soft['current'],soft['baseline']),
                f'failed inherited soft comparison at {hz} Hz')
        path = folder/f'accepted_{hz}.npz'
        with path.open('rb') as fp:
            digest = hashlib.file_digest(fp,'sha256').hexdigest()
        require(digest==row['events']['trace_sha256'],'changed recording at '+str(hz)+' Hz')
        checked[hz] = (path,audit,digest,half)
    return checked


def _attach(z,path,baseline):
    old,old_audit,digest,half = baseline
    require(np.isclose(z['half'],half),'roll dimensions differ from previous run')
    with np.load(path,allow_pickle=False) as f:
        z.update(_digits(z['raw'],f['cone_ratio']))
    with np.load(old,allow_pickle=False) as f:
        before = _digits(f['raw'],f['cone_ratio'])
        before['t'] = f['t']
    require(len(before['t'])==old_audit['steps'] and
            np.allclose(before['t'],np.arange(len(before['t']))/z['hz'],rtol=0.,atol=1.e-9),
            'invalid baseline clock')
    # The soft comparison embedded in the inherited audit has an even older
    # reference. Use the actual soft run on this clock for all comparisons.
    z['prior'] = old_audit['soft']['current']
    z['previous'] = before
    z['baseline_sha256'] = digest
    require(np.array_equal(z['saturated'][:,0,4].cumsum(),z['sat_steps']),
            'inconsistent R5 exposure')
    return z


def _compare(z,report):
    require(report['baseline_sha256']==z['baseline_sha256'],'wrong previous recording')
    require(report['hz']==z['hz'] and report['hand_order']==list(SIDES) and
            report['digits']==list(DIGITS),'wrong clock or channel order')
    decision = compare(report['current'],report['baseline'])
    require(decision['all_ten_clear'] and decision['stage_improved'] and
            not report.get('inherited_failures',[]) and not report.get('failures',[]) and
            not report['strict_failures'] and not report['improvement_failures'] and
            report['all_ten_clear'] and report['stage_improved'],
            'incomplete ten-digit audit')
    for data,totals in ((z,report['current']['logged_whole']),
                        (z['previous'],report['baseline']['whole'])):
        require(np.array_equal(data['counts'],totals['saturated_steps']) and
                np.array_equal(data['live'].sum(axis=0),totals['contact_steps']),
                'per-finger count disagrees with audit')
    require(not z['saturated'].any() and
            not np.any(report['current']['whole']['saturated_steps']),
            'saturation in replay or log')
    for soft,ten in ((z['current'], report['current']), (z['prior'],report['baseline'])):
        require(np.isclose(soft['r5']['lift']['peak_cone'],ten['lift_peak'],rtol=0.,
                           atol=LIMITS['cone_replay_tolerance']) and
                np.isclose(_jerk(soft),ten['rms_jerk_rad_s3']['closing']['both'],
                           rtol=1.e-8,atol=1.e-10),'different audit and display metrics')
    require(z['current']['r5']['lift']['peak_cone']<z['prior']['r5']['lift']['peak_cone']
            and _jerk(z['current'])<_jerk(z['prior']),'missing lift or closure improvement')


def traces():
    current = _validated(DIR,'balance')
    previous = _validated(PREVIOUS,'soft')
    trials = []
    for hz in (4000,2000):
        path,audit,_,half = current[hz]
        z = _attach(_read(path,hz,half,audit),path,previous[hz])
        _compare(z,audit['balance'])
        trials.append(z)
    require(min(z['t'][-1] for z in trials)>max(z['final_start'] for z in trials),
            'missing final hold')
    return trials


def _jerk(stats):
    return stats['motion']['closing']['both']['rms_jerk_rad_s3']


def _bands(z,end):
    """Logical OR within each column keeps even a single weak, saturated step."""
    cols = np.rint((BAND_WIDTH-1)*z['t']/end).astype(int)
    values = np.zeros((BAND_WIDTH,2,5),np.uint8)
    level = z['live'].astype(np.uint8)+z['saturated'].astype(np.uint8)
    np.maximum.at(values,cols,level)
    return values


def _stripe(p,x,y,row,height,normal,limit):
    cuts = np.r_[0,1+np.flatnonzero(np.diff(row)),len(row)]
    for a,b in zip(cuts,cuts[1:]):
        color = (GRID,normal,limit)[row[a]]
        p.rectangle((x+int(a),y,x+int(b)-1,y+height-1),fill=color)


def _ms(value):
    return f'{value:.2f}'.rstrip('0').rstrip('.')


def _label(p,x,y,txt,width,color=WHITE,size=18,bold=True):
    while size>13 and font(size,bold).getlength(txt)>width:
        size -= 1
    put(p,x,y,txt,size,color,bold,'mm')


def _panel(trials):
    fine = trials[0]
    end = max(fine['t'][-1],fine['previous']['t'][-1])
    now,prior = _bands(fine,end),_bands(fine['previous'],end)
    block = Image.new('RGB',(1856,227),BG)
    p = ImageDraw.Draw(block)
    for h,title in enumerate(('右手','左手')):
        x = 612*h
        color = COLORS[h]
        p.rounded_rectangle((x,0,x+605,226),14,PANEL)
        put(p,x+17,25,title,23,color,True)
        for dx,txt,c in [(82,'上版饱和',LINE),(193,'本版接触',color),(304,'本版饱和',RED)]:
            p.rounded_rectangle((x+dx,20,x+dx+16,29),2,fill=c)
            put(p,x+dx+22,25,txt,17,MUTED)
        put(p,x+589,25,'饱和时长  /  ms',17,WHITE,True,'rm')
        p.line((x+16,44,x+589,44),GRID,1)
        for k,txt in enumerate(NAMES):
            y = 62+29*k
            put(p,x+61,y,txt,17,WHITE,True,'rm')
            _stripe(p,x+78,y-8,prior[:,h,k],5,GRID,LINE)
            _stripe(p,x+78,y,now[:,h,k],9,color,RED)
            stats = [_ms(z['counts'][h,k]*1000./fine['hz']) for z in (fine['previous'],fine)]
            _label(p,x+513,y+1,' → '.join(stats),158)
        for frac in np.linspace(0.,1.,5):
            xx = x+78+round(frac*(BAND_WIDTH-1))
            put(p,xx,208,f'{frac*end:.1f}s',15,MUTED,False,'mm')
        put(p,x+513,208,'上版  →  本版',16,MUTED,False,'mm')
    _readings(p,trials)
    return block,end


def _readings(p,trials):
    p.rounded_rectangle((1236,0,1855,226),14,PANEL)
    put(p,1255,25,'上版  →  本版',20,WHITE,True)
    rows = ('提卷时右小指峰值','十指饱和合计  /  ms','任一指饱和  /  ms',
            '合拢 RMS  /  rad/s³','右食指滑移  /  mm')
    for r,txt in enumerate(rows):
        put(p,1255,66+r*35,txt,17,MUTED)
    p.line((1254,44,1836,44),GRID,1)
    for x,z in zip((1533,1740),trials):
        unit = 1000./z['hz']
        put(p,x,25,f'{unit:.2f} ms',21,WHITE,True,'mm')
        stats = []
        for record,data in [(z['prior'],z['previous']),(z['current'],z)]:
            stats.append((_percent(record['r5']['lift']['peak_cone']),
                        _ms(data['counts'].sum()*unit),
                        _ms(data['saturated'].any(axis=(1,2)).sum()*unit),
                        f'{_jerk(record):.2f}',f"{record['right_index_slip_mm']:.3f}"))
        for r,values in enumerate(zip(*stats)):
            _label(p,x,66+r*35,' → '.join(values),197,TEAL if r in (0,1,3) else WHITE,19)


def _playhead(p,z,i,end):
    x = 110+round((BAND_WIDTH-1)*z['t'][i]/end)
    for h,color in enumerate(COLORS):
        xx = x+612*h
        p.polygon([(xx-5,848),(xx+5,848),(xx,854)],WHITE)
        p.line((xx,854,xx,991),WHITE,1)
        for k in range(5):
            y = 864+29*k
            dot = RED if z['saturated'][i,h,k] else color if z['live'][i,h,k] else GRID
            p.ellipse((xx-4,y,xx+4,y+8),fill=dot,outline=WHITE)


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
    put(p,1887,44,f'{t:.2f} / {end:.2f} s      1.0×',24,WHITE,False,'rm')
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
    _plate(p,640,728,'右小指摩擦利用率    '+_percent(fine['cone'][i]),LINE,'center')
    block,span = segments
    frame.paste(block,(32,802))
    _playhead(p,fine,i,span)
    put(p,33,1053,'仿真   /   躯干固定，手臂力矩控制，手指肌肉驱动。时间带步长 0.25 ms，饱和阈值 99.9999%，计入微弱接触。',19,MUTED)
    put(p,1887,1053,'十指合计逐指累加，任一指饱和按时间去重。合拢 RMS 为双手指关节加加速度均方根。',
        19,MUTED,False,'rm')
    return frame


def _verify(movie,count):
    """Decode every camera view, including the frames between phase changes."""
    stream=ff.read_frames(str(movie),pix_fmt='rgb24')
    seen=0
    first=None
    last=None
    try:
        meta=next(stream)
        require(meta['size']==SIZE and meta['fps']==SIM_HZ and abs(meta['duration']-count/SIM_HZ)<.02,
                'unexpected encoded size, duration or rate')
        for data in stream:
            rgb=np.frombuffer(data,dtype=np.uint8).reshape(SIZE[1],SIZE[0],3)
            panels=[]
            for x,y,w,h in (MAIN,TOP,BACK):
                roi=rgb[y+61:y+h-44:4,x+10:x+w-10:4]
                require(roi.mean()>24 and roi.std()>10 and roi.max()>135,
                        f'blank camera at frame {seen}')
                panels.append(roi.astype(np.float32))
            if not seen:
                first=panels
            if seen in (count//2,count-1):
                require(all(np.mean(abs(p-q))>1.0 for p,q in zip(panels,first)),
                        f'no change from first view at frame {seen}')
                if last is not None:
                    require(np.mean(abs(panels[0]-last[0]))>2.0,'missing second handoff')
                last=panels
            seen+=1
    finally:
        stream.close()
    require(seen==count,'incomplete video')


def main(preview=False):
    trials = traces()
    fine = trials[0]
    times = timeline(trials)
    cfg = _graphics(fine['half'])
    chart = _panel(trials)
    cameras = [_cameras(cfg,z,np.minimum(times,z['t'][-1]),j==0) for j,z in enumerate(trials)]
    with mj.Renderer(cfg[0],MAIN[3],MAIN[2],max_geom=6500) as renderer:
        def at(k):
            return compose(k,times,renderer,cfg,trials,cameras,chart)
        if preview:
            stamps = [0.,(fine['grip']+fine['lift_start'])*.5,np.mean(fine['windows']['lift']),
                      fine['shift_start'],fine['solo_start'],fine['return_start'],
                      np.mean(fine['windows']['receive']),(fine['reshift_start']+fine['rerelease_start'])*.5,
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
            writer = ff.write_frames(str(movie),SIZE,fps=SIM_HZ,codec='libx264',pix_fmt_out='yuv420p',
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
