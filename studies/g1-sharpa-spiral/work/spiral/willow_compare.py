"""Same fixed camera and clock for the transition from wrapping to shears."""
import argparse
import json
from pathlib import Path
from contextlib import ExitStack
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw

from maple_body_movie import (ROOT, FRAME, FPS, KEYS, bg, muted, gold, teal, white, label,
    digest, encoder, fingerprint, m, mj, ff, view, camera, d, samples)
from willow_evidence import read, require, BASE
from willow_body import Q

FILE = 'G1_Sharpa_posture.mp4'
META = 'posture_checks.json'
CAMERA = (57., -7., 1.96, .13, 0., .68)
TICKS = np.arange(6500, 11000, 10)
LEFT = (32, 974)
TOP, W, H = 114, 914, 820


def records(key):
    report = read(key+'_willow')
    require(report['passed'] and report['case']==key and report['baseline']==BASE,
            'unverified posture pair')
    result, signals = [], []
    for name, role in ((BASE, 'before'), (key, 'after')):
        case = name+'Half'
        row = read(name+'_body')
        path = ROOT/(name+'_body.npz')
        sha = report['pairs'][1][role]['sha256']
        require(row['case']==name and row['passed'] and row['sample_hz']==500
                and row['pairs'][1]['dt_ms']==.25 and row['pairs'][1]['sha256']==sha
                and row['sha256']==digest(path), 'body data clock or digest')
        with np.load(path, allow_pickle=False) as z:
            require(z[case+'_sha256'].item()==sha, 'wrong trajectory')
            q = z[case+'_q']
        require(q.shape==(16001,len(Q)) and np.isfinite(q).all(), 'posture samples')
        # All angles shown below use the actual 500 Hz body states.
        xyz=q[:,4:7]
        norm=np.linalg.norm(xyz,axis=1)
        roll=xyz[:,0]*np.divide(2*np.arctan2(norm,q[:,3]),norm,out=np.full_like(norm,2.),where=norm>0)
        angles=np.rad2deg(np.column_stack((roll,q[:,10],q[:,16],q[:,21])))
        signals.append((angles, q[TICKS]))
        result.append(dict(case=case,sha256=sha,angle_sha256=fingerprint(angles),
                           frame_sha256=fingerprint(q[TICKS])))
    return dict(file=FILE,trial=key,records=result,size=list(FRAME),camera=list(CAMERA),
                fps=FPS,frames=len(TICKS),speed=.5,simulation_range_s=[13.,22.],
                sampling_hz=500,ticks=TICKS.tolist()),signals


def panels(info, signals):
    out=[]
    for row, (_, frames) in zip(info['records'],signals,strict=True):
        f=ROOT/(row['case']+'.npz')
        require(digest(f)==row['sha256'],'simulation hash')
        with np.load(f,allow_pickle=False) as dump:
            z={k:dump[k] for k in KEYS}
        np.testing.assert_array_equal(z['body_q'][TICKS][:,Q],frames)
        np.testing.assert_allclose(z['t'][TICKS]+5.6,TICKS/500.,atol=1.e-11,rtol=0.)
        out.append(z)
    return out


def draw_frame(tick,views,signals):
    image=Image.new('RGB',FRAME,bg)
    draw=ImageDraw.Draw(image)
    label(draw,32,37,'从绕带到取剪',37,white,True)
    label(draw,356,39,'同一机位  /  细步长 0.25 ms  /  双脚支撑',24,muted)
    label(draw,1888,39,f'仿真时间  {tick/500:.2f} s      0.5 倍速',26,white,True,'rm')
    for i,(left,panel,(angles,_)) in enumerate(zip(LEFT,views,signals,strict=True)):
        colour=(gold,teal)[i]
        label(draw,left,87,('上版    躯干回正','本版    跟随右手转移重心')[i],26,colour,True)
        image.paste(panel if isinstance(panel,Image.Image) else Image.fromarray(panel),(left,TOP))
        roll,lk,rk,pitch=angles[tick]
        for j,(name,v) in enumerate(zip(('骨盆侧倾','左膝','右膝','腰部俯仰'),(roll,lk,rk,pitch))):
            label(draw,left+230*j,972,f'{name}   {v:z.1f}°',22,white,True)
    draw.line((32,1011,1888,1011),fill='#314757',width=5)
    draw.line((32,1011,32+round(1856*(tick-6490)/4500),1011),fill=teal,width=5)
    label(draw,32,1045,'单台 G1  /  双 Sharpa Wave    ·    固定前臂与模拟触觉，未经实机验证',21,muted)
    label(draw,1888,1045,'全身动力学仿真    ·    500 Hz 状态记录',21,muted,False,'rm')
    return image


def decode(path,targets):
    stream=ff.read_frames(str(path),pix_fmt='rgb24')
    error,contrast=[],[]
    try:
        meta=next(stream)
        require(meta['codec']=='h264' and meta['fps']==FPS and meta['size']==FRAME,'posture format')
        for packet,frames in zip(stream,targets,strict=True):
            x=np.frombuffer(packet,np.uint8).reshape(1080,1920,3)
            y=np.stack([x[TOP:TOP+H:6,l:l+W:6] for l in LEFT])
            error.append(abs(y.astype(float)-frames).mean((1,2,3)))
            contrast.append(y.std((1,2,3)))
    finally:
        stream.close()
    return dict(worst_mae=float(np.max(error)),min_std=float(np.min(contrast)),matches=len(error)*2)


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
                image=draw_frame(tick,frames,signals)
                if tick==8460:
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
