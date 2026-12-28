"""Matched 0.25 ms views from cutting through release, with waist-pitch traces."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw

from birch_body import FOLLOW, SETDOWN
from birch_evidence import read, require, BASE
from maple_body import Q
from maple_body_movie import (ROOT, FRAME, FPS, KEYS, SHOTS, bg, muted, gold, teal, white,
                              label, digest, encoder, fingerprint, m, mj, view, camera, d, samples)
from willow_compare import FILE, META, CAMERA, LEFT, TOP, W, H, decode

HZ = 500
START, STOP = (round(t*HZ) for t in FOLLOW)
TICKS = np.arange(START, STOP, HZ//(2*FPS))
LOW, HIGH = (round(t*HZ) for t in SETDOWN)


def setdown_pitch(angles):
    return float(np.ptp(angles[LOW:HIGH+1,-1]))


def angles_deg(q):
    require(q.shape==(16001,len(Q)) and np.isfinite(q).all()
            and np.max(abs(np.linalg.norm(q[:,3:7],axis=1)-1.)) < 1.e-7
            and q[:,3].min()>0., 'posture samples')
    norm = np.linalg.norm(q[:,4:7],axis=1)
    roll = q[:,4]*np.divide(2*np.arctan2(norm,q[:,3]),norm,out=np.full_like(norm,2.),where=norm>0.)
    return np.rad2deg(np.column_stack((roll,q[:,10],q[:,16],q[:,21])))


def records(key):
    report = read(key+'_birch')
    require(report['passed'] is True and report['case']==key and report['baseline']==BASE,
            'unverified posture pair')
    current = read(key+'_body')
    report_body = current['pairs'][1]
    result, signals = [], []
    for name, role in ((BASE, 'before'), (key, 'after')):
        case = name+'Half'
        row = current if name==key else read(name+'_body')
        path = ROOT/(name+'_body.npz')
        sha = report['pairs'][1][role]['sha256']
        trial = row['pairs'][1]
        require(row['case']==name and row['passed'] is True and row['sample_hz']==HZ
                and trial['case']==case and trial['dt_ms']==.25 and trial['sha256']==sha
                and row['sha256']==digest(path), 'body data clock or digest')
        with np.load(path, allow_pickle=False) as z:
            require(z[case+'_sha256'].item()==sha, 'wrong trajectory')
            q = z[case+'_q']
        angles = angles_deg(q)
        ranges = np.ptp(angles[START:STOP+1],axis=0)
        if role=='after':
            target = trial['follow']
            require((target['start_s'],target['end_s'])==FOLLOW, 'follow interval')
            np.testing.assert_allclose(ranges,[target['pelvis_roll_range_deg'],
                                       *target['knee_range_deg_LR'],
                                       target['waist_yaw_roll_pitch_range_deg'][2]],atol=1.e-7,rtol=0.)
        if role=='before':
            require(report_body['before_follow']['sha256']==sha,'other set-down recording')
        summary = report_body['follow' if role=='after' else 'before_follow']['setdown']
        require((summary['start_s'],summary['end_s'])==SETDOWN, 'set-down interval')
        np.testing.assert_allclose(setdown_pitch(angles),summary['waist_yaw_roll_pitch_range_deg'][2],
                                   atol=1.e-7,rtol=0.)
        signals.append((angles, q[TICKS]))
        result.append(dict(case=case,sha256=sha,angle_sha256=fingerprint(angles),
                           frame_sha256=fingerprint(q[TICKS]),ranges_deg=ranges.tolist(),
                           setdown_pitch_deg=setdown_pitch(angles)))
    pitch = np.stack([a[START:STOP+1,-1] for a,_ in signals])
    bound = float(max(1.,np.ceil(abs(pitch).max())))
    return dict(file=FILE,trial=key,records=result,size=list(FRAME),camera=list(CAMERA),
                fps=FPS,frames=len(TICKS),speed=.5,simulation_range_s=list(FOLLOW),
                sampling_hz=HZ,ticks=TICKS.tolist(),pitch_bound_deg=bound,
                pitch_sha256=fingerprint(pitch),setdown_s=list(SETDOWN)),signals


def panels(info, signals):
    out=[]
    for row, (_, frames) in zip(info['records'],signals,strict=True):
        f=ROOT/(row['case']+'.npz')
        require(digest(f)==row['sha256'],'simulation hash')
        with np.load(f,allow_pickle=False) as dump:
            z={k:dump[k] for k in KEYS}
        np.testing.assert_array_equal(z['body_q'][TICKS][:,Q],frames)
        np.testing.assert_allclose(z['t'][TICKS]+5.6,TICKS/HZ,atol=1.e-11,rtol=0.)
        out.append(z)
    return out


def pitch_graph(angles, bound):
    # Every 500 Hz sample contributes. Both panels have the same symmetric scale.
    values = angles[START:STOP+1,-1]
    require(bound>=np.abs(values).max() and bound>0., 'clipped posture curve')
    points = np.rint(np.c_[np.linspace(0,310,len(values)), -30*values/bound]).astype(int)
    return list(map(tuple,points.tolist()))


def draw_frame(tick,views,signals,graphs,bound):
    image=Image.new('RGB',FRAME,bg)
    draw=ImageDraw.Draw(image)
    stage=next(name for end,name,_ in SHOTS if tick < end*(HZ//FPS))
    label(draw,32,37,'从裁切到松手',36,white,True)
    label(draw,414,39,'同一机位   /   0.25 ms   /   双脚支撑',24,muted)
    label(draw,1302,39,stage,26,teal,True,'rm')
    label(draw,1888,39,f'仿真时间  {tick/HZ:.2f} s      0.5 倍速',26,white,True,'rm')
    for i,(left,panel,(angles,_),trace) in enumerate(zip(LEFT,views,signals,graphs,strict=True)):
        colour=(gold,teal)[i]
        label(draw,left,87,('上版','本版')[i],26,colour,True)
        travel=setdown_pitch(angles)
        interval=f'{SETDOWN[0]:.2f}–{SETDOWN[1]:.2f} s'
        label(draw,left+W,87,f'{interval}    放回剪刀时腰部俯仰范围   {travel:.3f}°',22,muted,False,'rm')
        image.paste(panel if isinstance(panel,Image.Image) else Image.fromarray(panel),(left,TOP))
        roll,lk,rk,pitch=angles[tick]
        for j,(name,v) in enumerate(zip(('骨盆侧倾','左膝','右膝'),(roll,lk,rk))):
            x = left + (0,148,289)[j]
            label(draw,x,965,name,19,muted)
            label(draw,x,1000,f'{v:z.2f}°',26,white,True)
        label(draw,left+526,965,'腰部俯仰',19,muted,False,'rm')
        label(draw,left+526,1000,f'{pitch:z.2f}°',26,white,True,'rm')
        x,y=left+W-310,985
        draw.rectangle((x+trace[LOW-START][0],y-31,x+trace[HIGH-START][0],y+31),fill='#284859')
        draw.line((x,y,x+310,y),fill='#496178')
        draw.line([(x+u,y+v) for u,v in trace],fill=colour,width=2)
        u,v=trace[tick-START]
        draw.line((x+u,y-31,x+u,y+31),fill=white)
        draw.ellipse((x+u-4,y+v-4,x+u+4,y+v+4),fill=colour,outline=white)
    label(draw,32,1051,'G1  /  双 Sharpa Wave    ·    固定前臂与模拟触觉，未经实机验证',20,muted)
    label(draw,1888,1051,f'腰部俯仰曲线   ±{bound:g}°     /     20.5–31.5 秒     /     500 Hz',20,muted,False,'rm')
    return image


def verify(key):
    dest=ROOT/(key+'_verified')
    item=json.loads((dest/META).read_text())
    info,_=records(key)
    require(item['source']==info and item['sha256']==digest(dest/FILE)
            and 0.<=item['worst_mae']<9. and item['min_std']>10.
            and item['matches']==2*len(TICKS),'posture comparison verification')
    print(FILE,item['matches'],'panels verified')


def render(key):
    info,signals=records(key)
    data=panels(info,signals)
    bound=info['pitch_bound_deg']
    graphs=[pitch_graph(angles,bound) for angles,_ in signals]
    dest=ROOT/(key+'_verified')
    targets=[]
    with TemporaryDirectory(dir=dest) as scratch:
        work=Path(scratch)
        with ExitStack() as stack:
            out=encoder(stack,work/FILE)
            renderer=stack.enter_context(mj.Renderer(m,height=H,width=W,max_geom=3000))
            cam=camera(*CAMERA[:3],CAMERA[3:])
            for tick in TICKS:
                frames=[]
                for z in data:
                    frames.append(view(renderer,z,tick,cam))
                    np.testing.assert_array_equal(d.qpos,z['body_q'][tick])
                targets.append(np.stack([samples(x) for x in frames]))
                image=draw_frame(tick,frames,signals,graphs,bound)
                if tick==11580:
                    image.resize((1440,810),Image.Resampling.LANCZOS).save(work/'posture.jpg',quality=95)
                out.send(image.tobytes())
        result=decode(work/FILE,targets)
        require(result['matches']==2*len(TICKS) and result['worst_mae']<9. and result['min_std']>10.,
                'bad encoded posture panels')
        (work/META).write_text(json.dumps(dict(source=info,sha256=digest(work/FILE),**result),
                                         indent=2,allow_nan=False)+'\n')
        for path in work.iterdir():
            path.replace(dest/path.name)
    verify(key)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('key')
    p.add_argument('--verify-only',action='store_true')
    a=p.parse_args()
    (verify if a.verify_only else render)(a.key)
