"""Local only. Pair 200 human frames with two independently simulated G1 runs."""
import argparse
import hashlib
import json

import numpy as np
from PIL import Image, ImageDraw

from cove_movie import BASE, comparison
from hemlock_sync import (ROOT, bg, camera, check, digest, ff, label, load_pair,
                          m, mj, muted, require, teal, view, white)
from wbc_view import center, gold

FILE = 'Human_G1_Sharpa_rates.mp4'
CHECKS = 'rates_checks.json'
FPS, COUNT = 25, 200
PANELS = ('human', 'coarse', 'fine')
LEFT, TOP, SIZE = (36,660,1284), 156, (600,442)
RATES = (2000,4000)
COLORS = (teal, '#93beff')
TICKS = np.arange(COUNT)*20+2800
TIME = TICKS/500
SOURCES = ROOT.parent/'forearm_spiral_75s_83s.mp4'
VERSIONS = ('', 'Half')
CAMERAS = ((188,-70,.478), (219,50,.476))
LOWER = ((48,103), (144,200))


def fingerprint(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def lower(i):
    return any(lo <= i < hi for lo,hi in LOWER)


def camera_path(z):
    """Use exactly the same poses for both panels, including the under-arm shots."""
    centers = .54*center + .46*z['x'][TICKS]
    return np.column_stack(([CAMERAS[lower(i)] for i in range(COUNT)], centers))


def source_frames():
    stream = ff.read_frames(str(SOURCES), pix_fmt='rgb24')
    try:
        meta = next(stream)
        require(meta['size'] == (1280,720) and meta['fps'] == FPS, 'reference format')
        for data in stream:
            yield Image.frombytes('RGB', (1280,720), data).crop((302,0,1279,720)).resize(
                SIZE, Image.Resampling.LANCZOS)
    finally:
        stream.close()


def signals(z, name, pair, hz):
    """Link the 25 Hz sample times to the 500 Hz body and native force clocks."""
    row = pair['after']
    audit = json.loads((ROOT/(name+'_audit.json')).read_text(encoding='utf-8'))
    require(pair['dt_ms'] == 1000/hz and float(z['dt']) == 1./hz
            and audit['sha256'] == row['sha256'] and audit['pass'] and all(audit['gates'].values()),
            'unverified replay or wrong rate')
    np.testing.assert_allclose(z['t'][TICKS]+5.6, TIME, atol=1.e-9, rtol=0.)
    body, q = z['body_q'][TICKS], z['q'][TICKS]
    np.testing.assert_array_equal(body[:,29:51],q[:,36:58])
    np.testing.assert_array_equal(body[:,58:80],q[:,7:29])
    require(np.isfinite(body).all(), 'body history')
    pulse = z['fn']
    require(pulse.shape == (16001,6) and np.isfinite(pulse).all() and pulse.min() >= 0., 'pad loads')
    edges = np.flatnonzero(np.diff(np.r_[0, (pulse.min(1)>.8).astype(int), 0]))
    require(len(edges) == 8, 'four three-finger handoffs expected')
    bounds = (edges.reshape(4,2)-[0,1])/500.
    np.testing.assert_allclose(bounds, audit['overlaps_s'], atol=1.e-9, rtol=0.)
    # The force log covers [5.60,13.56). The final video frame at 13.56 is
    # exactly the first point of the pre-cut trace, not a held previous sample.
    force = z['force_stats'][:,:2]
    np.testing.assert_allclose(force[:,0], 5.6+np.arange(round(hz*7.96))/hz, atol=1.e-9, rtol=0.)
    tension = z['tension'][TICKS]
    np.testing.assert_array_equal(force[::hz//FPS,1], tension[:-1])
    require(z['uncut_projection'][0] == tension[-1] and 0. < tension[-1] < 1.,
            'final reference frame tension')
    lo,hi = float(force[:,1].min()),float(force[:,1].max())
    np.testing.assert_allclose([lo,hi],[row['min_N'],row['max_N']],atol=1.e-10,rtol=0.)
    require(0. < lo < hi < 1., 'force outside chart')
    phi = z['phi'][TICKS]
    turns = (phi-phi[0])/(2*np.pi)
    require(np.isfinite(turns).all() and turns[-1] > 2., 'coil trajectory')
    stage = []
    for frame, j in enumerate(TICKS):
        held = np.flatnonzero((bounds[:,0]<=TIME[frame]) & (TIME[frame]<=bounds[:,1]))
        if len(held):
            stage.append(f'第 {held[0]+1} 次交接')
        else:
            force_r,force_l = pulse[j].reshape(2,3).sum(axis=1)
            stage.append('左手持卷' if force_l > force_r else '右手持卷')
    info = dict(name=name, hz=hz, displayed_dt_ms=1000/hz, simulation_sha256=row['sha256'],
                body_samples_sha256=fingerprint(body), force_samples_sha256=fingerprint(force),
                overlap_s=bounds.tolist(), min_N=lo, max_N=hi, tension_hz=hz,
                tension_samples=len(force), tension_window_s=[5.60,13.56],
                frame_tension_N=tension.tolist(), frame_turns=turns.tolist(), frame_stage=stage)
    return info, force


def describe(key, report, runs):
    metadata, waves = [], []
    for z,suffix,pair,hz in zip(runs,VERSIONS,report['pairs'],RATES,strict=True):
        info, force = signals(z,key+suffix,pair,hz)
        metadata.append(info)
        waves.append(force)
    for field in ('simulation_sha256','body_samples_sha256','force_samples_sha256'):
        require(metadata[0][field] != metadata[1][field], 'identical traces on both grids')
    poses = camera_path(runs[0])
    info = dict(trial=key,baseline=report['baseline'],file=FILE,frames=COUNT,fps=FPS,speed=1.,size=[1920,1080],
                source_sha256=digest(SOURCES),source_range_s=[75.,83.],reference_frame_range=[0,200],
                simulation_range_s=[5.60,13.60],last_simulation_frame_s=13.56,
                panel_order=list(PANELS),panel_size=list(SIZE),panel_x=list(LEFT),panel_y=TOP,
                body_hz=500,body_frame_indices=TICKS.tolist(),shared_camera_sha256=fingerprint(poses),
                lower_camera_frames=list(map(list,LOWER)),runs=metadata)
    return info, waves, poses


def x_at(t):
    return 440+(t-5.60)*(1844-440)/7.96


def chart(info, waves):
    layer = Image.new('RGB', (1920,1080), bg)
    draw = ImageDraw.Draw(layer)
    draw.rectangle((36,30,43,78),fill=teal)
    label(draw,68,53,'螺旋绕带',43,white,True)
    label(draw,303,56,'单台 G1  ×  双 Sharpa Wave    /    双步长同步回放',28,muted)
    label(draw,36,121,'真人示范',30,white,True)
    label(draw,36,641,'真人已有底层，仿真从裸前臂开始。',23,muted)
    draw.line((36,681,1884,681),fill='#314557',width=2)
    label(draw,36,717,'卷端张力',29,white,True)
    label(draw,193,718,'牛顿',21,muted)
    label(draw,440,718,'阴影表示两手共同持卷，白线标出当前帧',21,muted)
    for i,(row,force,col) in enumerate(zip(info['runs'],waves,COLORS,strict=True)):
        x = LEFT[i+1]
        label(draw,x,121,f"G1    {row['displayed_dt_ms']:.2f} ms",30,col,True)
        y = 808 + i*124
        label(draw,36,y-25,f"{row['displayed_dt_ms']:.2f} ms",28,col,True)
        label(draw,362,y-25,f"{row['hz']:,} Hz",21,muted,False,'rm')
        label(draw,36,y+25,f"范围   {row['min_N']:.3f} – {row['max_N']:.3f} N",23,white)
        for a,b in row['overlap_s']:
            draw.rectangle((round(x_at(a)),y-48,round(x_at(b)),y+48),fill='#4d4336')
        for v in (0.,.5,1.):
            h=y+48-round(v*96)
            draw.line((440,h,1844,h),fill='#34495a')
            label(draw,429,h,f'{v:g}',17,muted,False,'rm')
        pts = np.rint(np.column_stack((x_at(force[:,0]),y+48-96*force[:,1]))).astype(int)
        draw.line([tuple(p) for p in pts.tolist()],fill=col,width=2)
    for t in (5.6,6.6,7.6,8.6,9.6,10.6,11.6,12.6,13.56):
        label(draw,round(x_at(t)),1009,f'{t:.2f} s',18,muted,False,'mm')
    label(draw,36,1051,'两组仿真使用相同控制参数和相机，各自从取卷开始独立积分。',22,muted)
    label(draw,1884,1051,'模拟触觉与布料接触    /    未经实机验证',22,muted,False,'rm')
    return layer


def layout(i, panels, layer, info):
    frame = layer.copy()
    draw = ImageDraw.Draw(frame)
    label(draw,1884,55,f'原速     ·     {i+1:03d} / 200 帧      /      仿真时间   {TIME[i]:05.2f} s',
          26,white,False,'rm')
    label(draw,636,121,f'有来医生    ·    01:{15+i/FPS:05.2f}',22,muted,False,'rm')
    for x,img in zip(LEFT,panels,strict=True):
        require(img.size == SIZE and img.mode == 'RGB', 'wrong view size')
        frame.paste(img,(x,TOP))
    label(draw,1884,718,'下方视角，隐藏桌面' if lower(i) else '上方视角',21,muted,False,'rm')
    u = round(x_at(TIME[i]))
    draw.line((u,755,u,985),fill=white,width=2)
    for n,(x,row,col) in enumerate(zip(LEFT[1:],info['runs'],COLORS,strict=True)):
        stage = row['frame_stage'][i]
        label(draw,x+600,121,stage,24,gold if '交接' in stage else white,True,'rm')
        tension,turns = row['frame_tension_N'][i],row['frame_turns'][i]
        label(draw,x,641,f'当前张力   {tension:.3f} N',24,white,True)
        label(draw,x+600,641,f'卷绕   {turns:.2f} 圈',24,col,True,'rm')
        v = 856 + n*124 - round(tension*96)
        draw.ellipse((u-6,v-6,u+6,v+6),fill=col,outline=white,width=2)
    return frame


def decode(path, targets):
    """Check human and both actual solver views against their own pre-encode pixels."""
    stream = ff.read_frames(str(path),pix_fmt='rgb24')
    errors, levels = [], []
    try:
        meta = next(stream)
        require(meta['codec']=='h264' and meta['fps']==FPS and meta['size']==(1920,1080),
                'unexpected movie encoding')
        for data,expected in zip(stream,targets,strict=True):
            rgb = np.frombuffer(data,np.uint8).reshape(1080,1920,3)
            got = np.stack([rgb[TOP:TOP+SIZE[1]:4,x:x+SIZE[0]:4] for x in LEFT])
            errors.append(np.abs(expected.astype(float)-got).mean(axis=(1,2,3)))
            levels.append([(p.mean(),p.std()) for p in got])
    finally:
        stream.close()
    errors = np.asarray(errors)
    require(errors.shape==(COUNT,3) and errors.max()<9., 'frame mismatch')
    low = np.min(levels,axis=0)
    out = {}
    for i,role in enumerate(PANELS):
        out[role] = dict(frames=len(errors), worst_frame_mae=float(errors[:,i].max()),
                         min_mean=float(low[i,0]),min_std=float(low[i,1]))
    return out


def validate(dest, expected):
    item, = json.loads((dest/CHECKS).read_text(encoding='utf-8'))
    require(all(item[k] == v for k,v in expected.items()) and digest(dest/FILE)==item['sha256']
            and set(item['panels'])==set(PANELS) and item['source_matches']==COUNT
            and item['robot_matches']==2*COUNT, 'simultaneous replay metadata')
    for p in item['panels'].values():
        require(p['frames']==COUNT and 0.<=p['worst_frame_mae']<9. and p['min_mean']>40.
                and p['min_std']>10., 'panel quality')
    print(FILE, 'verified 200 human + 200 coarse + 200 fine frames')


def verify(key, *, compare=comparison):
    report = compare(ROOT,key)
    with np.load(ROOT/(key+'.npz'),allow_pickle=False) as coarse, \
         np.load(ROOT/(key+'Half.npz'),allow_pickle=False) as fine:
        for suffix,pair in zip(VERSIONS,report['pairs'],strict=True):
            require(digest(ROOT/(key+suffix+'.npz'))==pair['after']['sha256'],'replay fingerprint')
        expected,_,_ = describe(key,report,(coarse,fine))
    validate(ROOT/(key+'_verified'),expected)


def run(key, *, compare=comparison):
    report = compare(ROOT,key)
    dest,details,coarse = load_pair(key)
    require(details['main']['sha256']==report['pairs'][0]['after']['sha256'],'coarse trial')
    for suffix,pair in zip(VERSIONS,report['pairs'],strict=True):
        check(key+suffix,pair['after']['sha256'])
    with np.load(ROOT/(key+'Half.npz'),allow_pickle=False) as raw:
        fine = {k:raw[k] for k in ('dt','t','body_q','q','fn','force_stats','tension','uncut_projection',
                                  'phi','tool','x','axis','sense','logkey','floor_z','rows','web','refine',
                                  'paid','dynamics')}
    runs = coarse,fine
    info,waves,poses = describe(key,report,runs)
    layer = chart(info,waves)
    path = dest/FILE
    writer = ff.write_frames(str(path),(1920,1080),fps=FPS,codec='libx264',macro_block_size=1,
                             ffmpeg_log_level='error',output_params=['-crf','15','-preset','fast',
                             '-threads','4','-movflags','+faststart'])
    writer.send(None)
    targets = []
    try:
        with mj.Renderer(m,height=SIZE[1],width=SIZE[0],max_geom=3000) as renderer:
            for i,(reference,pose) in enumerate(zip(source_frames(),poses,strict=True)):
                cam = camera(*pose[:3],pose[3:])
                panels = [reference]+[view(renderer,z,TICKS[i],cam) for z in runs]
                targets.append(np.stack([np.asarray(img)[::4,::4] for img in panels]))
                frame = layout(i,panels,layer,info)
                if i in (14,116,162):
                    frame.resize((1440,810),Image.Resampling.LANCZOS).save(
                        dest/f'rates{i:03d}.jpg',quality=95)
                writer.send(frame.tobytes())
    finally:
        writer.close()
    results = decode(path,targets)
    require(digest(SOURCES)==info['source_sha256'],'changed reference')
    record = dict(**info,sha256=digest(path),panels=results,source_matches=COUNT,robot_matches=2*COUNT)
    (dest/CHECKS).write_text(json.dumps([record],indent=2,allow_nan=False)+'\n')
    validate(dest,info)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('key')
    parser.add_argument('--verify-only',action='store_true')
    args = parser.parse_args()
    (verify if args.verify_only else run)(args.key)
