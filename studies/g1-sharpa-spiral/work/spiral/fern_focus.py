"""Local quarter-speed fourth exchange with a common camera and all four native traces."""
import argparse
import json

import numpy as np
from PIL import Image, ImageDraw

from bay_movie import VIOLET, bg, gold, label, muted, teal, white
from catch_evidence import SAMPLES, WINDOW, fourth
from cove_focus import DIGITS, END, FILE, FPS, START, TICKS, anatomy, bounds_for
from cove_rates import (COLORS, LEFT, PANELS, SIZE, SOURCES, TOP, VERSIONS,
                        fingerprint, source_frames)
from fern_movie import RATES, comparison, verify_badges
from hemlock_sync import (ROOT, camera, check, digest, ff, load_pair, m, mj, minimum,
                          native_rms, require, view)

QA = 'focus_checks.json'
ROLES = ('before', 'after')
COLS = (36, 978)
CAM = (222, 41, .456)
CLIP = slice((START-560)//4, (END-560)//4)
COUNT = END-START
FRAME = (1920,1080)
COMPONENTS = (*PANELS, 'chart')
RENDER_ARRAYS = ('dt','t','body_q','q','fn','force_stats','tension','fourth_left','tool',
                 'x','axis','sense','logkey','floor_z','rows','web','refine','paid','dynamics')


def envelope(q, hz, row):
    """Third differences use padded native samples. Never differentiate the 25 Hz movie."""
    require(hz in RATES and fourth(q, hz) == row, 'native fourth measurements')
    j = np.abs(np.diff(q, n=3, axis=0))*float(hz)**3
    ts = SAMPLES[0] + (np.arange(len(j)) + 1.5)/hz
    keep = (ts >= WINDOW[0]) & (ts < WINDOW[1])
    t, peak = ts[keep], j[keep].max(axis=1)
    require(len(t) == hz and peak.max() == row['peak'] and t[peak.argmax()] == row['time_s'],
            'native peak clock')
    return t, peak


def trajectory(case, suffix, pair, role, hz):
    name = case+suffix
    sha = pair[role]['sha256']
    require(pair['dt_ms']==1000/hz and digest(ROOT/(name+'.npz')) == sha, 'trial identity')
    bounds = bounds_for(name,sha)
    with np.load(ROOT/(case+'_catch.npz'),allow_pickle=False) as raw:
        q = raw[name]
    with np.load(ROOT/(name+'.npz'),allow_pickle=False) as raw:
        require(float(raw['dt'])==1./hz,'unmatched integration rate')
        np.testing.assert_array_equal(q,raw['fourth_left'])
        np.testing.assert_array_equal(q[::hz//500],raw['q'][5840:6360,36:58])
        body = raw['body_q'][5*TICKS]
        np.testing.assert_array_equal(body[:,29:51],raw['q'][5*TICKS,36:58])
        np.testing.assert_allclose(raw['t'][5*TICKS]+5.6, TICKS/100, atol=1.e-9, rtol=0.)
    row = pair[role+'_native']
    joint,digit = anatomy(row['joint'])
    ts,wave = envelope(q,hz,row)
    return dict(name=name, sha256=sha, body_sha256=fingerprint(body),
                waveform_sha256=fingerprint(wave), joint=joint, digit=digit, native=row,
                overlap_s=bounds, min_thumb_um=1000.*pair[role+'_solver_gap_mm']), (ts,wave)


def describe(key, report):
    grids, traces = [], []
    for suffix,pair,hz,clock in zip(VERSIONS,report['pairs'],RATES,('coarse','fine'),strict=True):
        grid = dict(hz=hz,dt_ms=pair['dt_ms'],samples=hz,
                    peak_change_pct=report[clock+'_peak_change_pct'])
        curves = []
        for case,role in zip((report['baseline'],key),ROLES,strict=True):
            grid[role],curve = trajectory(case,suffix,pair,role,hz)
            curves.append(curve)
        grids.append(grid)
        traces.append(curves)
    for field in ('sha256','body_sha256','waveform_sha256'):
        require(grids[0]['after'][field]!=grids[1]['after'][field],'reused simulation')
    high = max(g[r]['native']['peak'] for g in grids for r in ROLES)
    info = dict(file=FILE,trial=key,baseline=report['baseline'],transfer_number=4,
                frames=COUNT,size=list(FRAME),fps=FPS,speed=.25,source_matches=COUNT,
                robot_matches=2*COUNT,chart_matches=COUNT,distinct_reference_frames=40,
                reference_frame_range=[CLIP.start,CLIP.stop],source_range_s=[80.84,82.44],
                simulation_range_s=[START/100,END/100],source_sha256=digest(SOURCES),
                body_hz=500,body_indices=(5*TICKS).tolist(),panel_order=list(PANELS),
                shared_camera=list(CAM),grids=grids,displayed_dt_ms=[.50,.25],
                jerk_hz=list(RATES),jerk_window_s=list(WINDOW),jerk_plot_axis='linear',
                jerk_limit_rad_s3=float(1000.*np.ceil(high/1000.)),gap_window_s=[0.,32.])
    return info,traces


def xp(x, t):
    return x + 245 + 633*(t-WINDOW[0])/(WINDOW[1]-WINDOW[0])


def header(info, legend):
    frame = Image.new('RGB',FRAME,bg)
    draw = ImageDraw.Draw(frame)
    draw.rectangle((36,30,43,78),fill=teal)
    label(draw,68,53,'第四次交接',42,white,True)
    label(draw,338,56,'G1  ×  双 Sharpa Wave     /    '+legend,27,muted)
    label(draw,36,121,'真人示范',30,white,True)
    label(draw,36,636,'全程左拇指与掌面最小间距    μm',24,white,True)
    label(draw,430,636,'调整前',21,gold,True)
    label(draw,513,636,'→',21,muted)
    label(draw,562,636,'调整后',21,teal,True)
    draw.line((36,674,1884,674),fill='#34495a',width=2)
    for panel,g,color in zip(LEFT[1:],info['grids'],COLORS,strict=True):
        label(draw,panel,121,f"G1    {g['dt_ms']:.2f} ms",30,color,True)
        label(draw,panel,636,f"{g['before']['min_thumb_um']:.5f}",27,gold,True)
        label(draw,panel+165,636,'→',23,muted)
        label(draw,panel+208,636,f"{g['after']['min_thumb_um']:.5f}",27,teal,True)
        diff = g['after']['min_thumb_um']-g['before']['min_thumb_um']
        label(draw,panel+600,636,f'{diff:+.5f} μm',23,white,True,'rm')
    return frame


def chart(info, traces):
    """Keep both rows on each grid separate so the new line cannot cover the old one."""
    frame = header(info,'紫色标记左手角加加速度峰值对应的手指')
    draw = ImageDraw.Draw(frame)
    top = info['jerk_limit_rad_s3']
    for x,g,curves,color in zip(COLS,info['grids'],traces,COLORS,strict=True):
        label(draw,x,718,f"{g['dt_ms']:.2f} ms",29,color,True)
        label(draw,x+154,718,f"{g['hz']:,} Hz",21,muted)
        label(draw,x+300,718,'左手角加加速度峰值    rad/s³',23,white,True)
        label(draw,x+878,718,f"{g['peak_change_pct']:+.2f}%",29,teal,True,'rm')
        for i,((t,wave),role,title,col) in enumerate(zip(curves,ROLES,('调整前','调整后'),
                                                         (gold,teal),strict=True)):
            y = 810+108*i
            sample = g[role]
            label(draw,x,y-32,title+'   '+DIGITS[sample['digit']],20,col,True)
            label(draw,x,y,f'{wave.max():,.1f}',27,white,True)
            label(draw,x,y+31,f"{sample['native']['time_s']:.6f} s",17,muted)
            a,b = sample['overlap_s']
            left,right = round(xp(x,max(a,WINDOW[0]))),round(xp(x,min(b,WINDOW[1])))
            require(left < right,'handoff outside chart')
            draw.rectangle((left,y-38,right,y+38),fill='#263d50')
            for h,value in ((y-38,top),(y+38,0.)):
                draw.line((x+245,h,x+878,h),fill='#41546a')
                label(draw,x+232,h,f'{value:g}',17,muted,False,'rm')
            require(0. <= wave.min() <= wave.max() <= top,'clipped peaks')
            pts = np.rint(np.c_[xp(x,t),y+38-76*wave/top]).astype(int).tolist()
            draw.line([tuple(p) for p in pts],fill=col,width=2)
            u,v = pts[wave.argmax()]
            draw.ellipse((u-4,v-4,u+4,v+4),fill=white)
        for tick in np.linspace(*WINDOW,5):
            label(draw,round(xp(x,tick)),987,f'{tick:.2f} s',18,muted,False,'mm')
    label(draw,36,1041,'曲线取左手 22 个关节的最大绝对值。阴影表示双手共同持卷，白点标出峰值。',21,muted)
    label(draw,1884,1041,'真人按原帧慢放，机器人每秒取 100 个仿真姿态。',21,muted,False,'rm')
    return frame


def layout(i, images, layer, info, *, jerk_cursor=True):
    t = (i+START)/100
    frame = layer.copy()
    draw = ImageDraw.Draw(frame)
    label(draw,1884,55,f'仿真时间   {t:.2f} s       /       0.25 倍速',28,white,False,'rm')
    label(draw,636,121,f'有来医生    ·    01:{15+(CLIP.start+i//4)/FPS:05.2f}',22,muted,False,'rm')
    for x,image in zip(LEFT,images,strict=True):
        require(image.mode=='RGB' and image.size==SIZE, 'focus frame')
        frame.paste(image,(x,TOP))
    for x,panel,grid in zip(COLS,LEFT[1:],info['grids'],strict=True):
        row = grid['after']
        a,b = row['overlap_s']
        hold = '右手持卷' if t<a else ('双手持卷' if t<=b else '左手持卷')
        marker = grid.get('marker_digit',row['digit'])
        label(draw,panel+600,121,f"左{DIGITS[marker]}   ·   {hold}",23,
              gold if a<=t<=b else white,True,'rm')
        if jerk_cursor and WINDOW[0]<=t<=WINDOW[1]:
            u = round(xp(x,t))
            draw.line((u,764,u,964),fill=white,width=2)
    return frame


def sample(rgb):
    return tuple(rgb[TOP:TOP+SIZE[1]:5,x:x+SIZE[0]:5] for x in LEFT)+(rgb[600::5,::5],)


def decode(path, targets):
    stream = ff.read_frames(str(path),pix_fmt='rgb24')
    errors, levels = [], []
    try:
        meta = next(stream)
        require(meta['codec']=='h264' and meta['fps']==FPS and meta['size']==FRAME,'focus format')
        for raw,target in zip(stream,targets,strict=True):
            actual = sample(np.frombuffer(raw,np.uint8).reshape(FRAME[1],FRAME[0],3))
            errors.append([np.abs(a.astype(float)-b).mean() for a,b in zip(actual,target,strict=True)])
            levels.append([(a.mean(),a.std()) for a in actual])
    finally:
        stream.close()
    require(len(errors)==COUNT and np.max(errors)<9.,'focus frame mismatch')
    low = np.min(levels,axis=0)
    return {name:dict(frames=COUNT,worst_frame_mae=float(np.max(errors,axis=0)[i]),
                      min_mean=float(low[i,0]),min_std=float(low[i,1]))
            for i,name in enumerate(COMPONENTS)}


def validate(dest, expected):
    item, = json.loads((dest/QA).read_text(encoding='utf-8'))
    require(all(item[k]==v for k,v in expected.items()) and digest(dest/FILE)==item['sha256']
            and set(item['panels'])==set(COMPONENTS),'focus report or movie changed')
    for name,row in item['panels'].items():
        require(row['frames']==COUNT and 0.<=row['worst_frame_mae']<9.
                and row['min_mean']>(20. if name=='chart' else 40.) and row['min_std']>10.,
                'focus panel quality')
    print(FILE,'160 human + 160 coarse + 160 fine frames and all four native traces verified')


def verify(key):
    verify_badges(ROOT,key,True)
    expected,_ = describe(key,comparison(ROOT,key))
    validate(ROOT/(key+'_verified'),expected)


def highlight(renderer, z, j, cam, digit):
    links = ('MC','PP','DP') if digit=='thumb' else ('PP','MP','DP')
    ids = [m.geom('left_'+digit+'_'+link+'_visual').id for link in links]
    colors = m.geom_rgba[ids].copy()
    try:
        m.geom_rgba[ids,:3] = VIOLET
        return view(renderer,z,j,cam)
    finally:
        m.geom_rgba[ids] = colors


def run(key, *, compare=comparison, badges=verify_badges, inspect=describe,
        paint=chart, compose=layout):
    report = compare(ROOT,key)
    badges(ROOT,key,True)
    dest,details,coarse = load_pair(key)
    require(details['main']['sha256']==report['pairs'][0]['after']['sha256'],'coarse identity')
    with np.load(ROOT/(key+'Half.npz'),allow_pickle=False) as raw:
        fine = {k:raw[k] for k in RENDER_ARRAYS}
    info,traces = inspect(key,report)
    runs = coarse,fine
    for z,pair,g in zip(runs,report['pairs'],info['grids'],strict=True):
        row = g['after']
        check(row['name'],row['sha256'])
        minimum(z,pair,g['hz'])
        native_rms(z,pair,g['hz'])
        require(fingerprint(z['body_q'][5*TICKS])==row['body_sha256'],'unexpected replay poses')
    reference = [frame for i,frame in enumerate(source_frames()) if CLIP.start<=i<CLIP.stop]
    require(len(reference)==40 and digest(SOURCES)==info['source_sha256'],'source frames')
    layer = paint(info,traces)
    path = dest/FILE
    writer = ff.write_frames(str(path),FRAME,fps=FPS,codec='libx264',macro_block_size=1,
                             ffmpeg_log_level='error',output_params=['-crf','15','-preset','fast',
                             '-threads','4','-movflags','+faststart'])
    writer.send(None)
    targets = []
    try:
        with mj.Renderer(m,height=SIZE[1],width=SIZE[0],max_geom=3000) as renderer:
            for i,k in enumerate(range(START,END)):
                j = k*5
                center = coarse['logkey'][j,3:6]+.026*coarse['axis'][j]+[0.,0.,.003]
                cam = camera(*CAM,center)
                images = [reference[i//4]]+[highlight(renderer,z,j,cam,g.get('marker_digit',g['after']['digit']))
                        for z,g in zip(runs,info['grids'],strict=True)]
                frame = compose(i,images,layer,info)
                targets.append(tuple(np.asarray(im)[::5,::5].copy() for im in images)
                               +(np.asarray(frame)[600::5,::5].copy(),))
                if k in (1144,1177,1189,1190,1192,1195,1198,1200,1214,1251,1303):
                    frame.resize((1440,810),Image.Resampling.LANCZOS).save(
                        dest/f'focus{k}.jpg',quality=95)
                writer.send(frame.tobytes())
    finally:
        writer.close()
    item = dict(**info,panels=decode(path,targets),sha256=digest(path))
    (dest/QA).write_text(json.dumps([item],indent=2,allow_nan=False)+'\n')
    validate(dest,info)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('key')
    parser.add_argument('--verify-only',action='store_true')
    args = parser.parse_args()
    (verify if args.verify_only else run)(args.key)
