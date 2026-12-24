"""Robot-only, matched close-ups of the cut, set-down and unloaded left hand."""
import argparse
import json

import numpy as np
from PIL import Image, ImageDraw

from bay_movie import bg, camera, ff, gold, label, m, mj, muted, teal, video, view, white
from bower_evidence import cut_projection
from reed_movie import BASE, comparison
from reed_wrist import FREE, RATE, ROOT, check, require, sha

FILE = 'Sharpa_cut_withdraw.mp4'
QA = 'tail_checks.json'
CLIPS = ((2025,2090),(2410,2570))  # centiseconds, exclusive end
TICKS = np.concatenate([np.arange(*clip) for clip in CLIPS])
CAMS = ((188,59,.360,[.308,-.057,.925]),(199,-6,.405,[.276,.23,.874]))
ROLES = ('before','after')
PANE = (912,540)


def measurements(report, wrist, role, case):
    rows = []
    for i,(suffix,hz) in enumerate((('',2000),('Half',4000))):
        name = case+suffix
        row = wrist['pairs'][i][role]
        pair = report['pairs'][i]
        cut = pair[role+'_precut']
        require(row['name']==name and row['source']==pair[role]['sha256']
                and pair['dt_ms']==1000/hz and row['left_roll_peak_N']==0.,'wrong wrist trial')
        with np.load(ROOT/(case+'_bower.npz'),allow_pickle=False) as archive:
            force = archive[name+'_precut']
        require(cut_projection(force,hz,cut['end_exclusive_s'])==cut
                and cut['nonpositive_steps']==0, 'signed tension')
        with np.load(ROOT/(case+'_left'+suffix+'.npz'),allow_pickle=False) as archive:
            angles = archive[name][FREE,:13]
        # The archive measures third differences strictly inside the 261 samples.
        jerk = np.diff(angles, n=3, axis=0)*float(RATE)**3
        wave = np.abs(jerk).max(axis=1)
        require(wave.shape==(258,) and wave.max()==row['free_peak_rad_s3']
                and np.sqrt(np.mean(jerk*jerk))==row['free_rms_rad_s3'], 'unloaded jerk')
        rows.append(dict(name=name, source=row['source'], hz=hz, wrist_mm=row['min_mm'],
                         wrist_time_s=row['time_s'], cut_s=cut['end_exclusive_s'],
                         min_N=cut['min_N'], min_time_s=cut['time_s'],
                         tail_N=force[-hz//50:].tolist(), free_rms=row['free_rms_rad_s3'],
                         free_peak=row['free_peak_rad_s3'], peak_s=(FREE.start+int(wave.argmax())+1.5)/RATE,
                         jerk_rad_s3=wave.tolist()))
    return rows


def metadata(key, *, compare=comparison, wrist_check=check):
    report = compare(ROOT,key)
    baseline = report['baseline']
    wrist = wrist_check(key)
    require(wrist['case']==key and wrist['baseline']==baseline and wrist['hz']==RATE
            and wrist['free_window_s']==[25.14,25.66] and wrist['wrist_window_s']==[20.,21.4],
            'window mismatch')
    records = {role:measurements(report,wrist,role,case)
               for role,case in zip(ROLES,(baseline,key),strict=True)}
    rows = records['before']+records['after']
    top_N = float(np.ceil(max(max(r['tail_N']) for r in rows)*20.)/20.)
    top_j = float(100*np.ceil(max(r['free_peak'] for r in rows)/100.))
    return dict(trial=key,baseline=baseline,file=FILE,frames=len(TICKS),fps=25,size=[1920,1080],
                speed=.25,source_matches=0,displayed_dt_ms=.5,probe_hz=RATE,precut_start_s=13.56,
                clips=[[v/100 for v in c] for c in CLIPS],cameras=list(map(list,CAMS)),
                wrist_window_s=wrist['wrist_window_s'], free_window_s=wrist['free_window_s'],
                tail_ms=20, joints=13, top_N=top_N,top_jerk=top_j,**records)


class WebSamples(dict):
    """Support both viewer access patterns without holding all 3,201 web frames."""
    def __getitem__(self, key):
        if isinstance(key,tuple):
            return super().__getitem__(key[0])[key[1:]]
        return super().__getitem__(key)


def trajectory(case, record):
    """Read the actual simulated poses. Retain only the web samples shown."""
    path = ROOT/(case+'.npz')
    require(sha(path)==record['source'],'wrong simulation')
    with np.load(path,allow_pickle=False) as raw:
        z = {k:raw[k] for k in ('body_q','q','tool','axis','x','sense','logkey','floor_z',
                                'refine','rows','t','dynamics','paid','fn')}
        require(float(raw['dt'])==.0005 and int(z['refine'])==4, 'coarse view')
        np.testing.assert_array_equal(raw['uncut_projection'][-40:],record['tail_N'])
        web = raw['web'][TICKS]
        z['web'] = WebSamples(zip(TICKS,web,strict=True))
    j = TICKS*5
    np.testing.assert_allclose(z['t'][j]+5.6,TICKS/100,atol=1.e-9,rtol=0.)
    np.testing.assert_array_equal(z['body_q'][j,22:51],z['q'][j,29:58])
    np.testing.assert_array_equal(z['body_q'][j,51:80],z['q'][j,:29])
    with np.load(ROOT/(case+'_left.npz'),allow_pickle=False) as archive:
        np.testing.assert_array_equal(z['q'][FREE,36:49],archive[case][FREE,:13])
    opened = z['logkey'][:,2]
    require(opened[2025*5]<11 and opened[2089*5]==11 and
            z['fn'][2410*5,3:].sum()>0 and not np.any(z['fn'][FREE,3:]), 'cut or release timing')
    return z


def panels(info, clip):
    """All four waveforms use identical bounds in each scene."""
    frame = Image.new('RGB',(1920,1080),bg)
    draw = ImageDraw.Draw(frame)
    draw.rectangle((40,31,47,79),fill=teal)
    title = ('剪断绷带','松卷与回撤')[clip]
    label(draw,68,54,title,41,white,True)
    label(draw,342,55,'G1  ×  双 Sharpa Wave     /     仿真步长 0.50 ms',26,muted)
    for side,(role,color) in enumerate(zip(ROLES,(gold,teal),strict=True)):
        x = 40+928*side
        label(draw,x,122,('调整前','调整后')[side],30,color,True)
        label(draw,x+125,122,info[role][0]['name'],22,muted)
        labels = (('步长','最低张力','左腕与躯干间距','剪断前 20 ms 的卷端张力   mN'),
                  ('步长','三指 RMS','三指峰值','左手三指角加加速度    rad/s³'))[clip]
        for u,s in zip((18,156,324,560),labels,strict=True):
            label(draw,x+u,749,s,21,white,True)
        for n,row in enumerate(info[role]):
            y = 823+n*113
            draw.rounded_rectangle((x,y-49,x+912,y+49),8,fill='#152939')
            label(draw,x+18,y-13,f"{1000/row['hz']:.2f} ms",23,color,True)
            label(draw,x+18,y+19,f"{row['hz']:,} Hz",17,muted)
            if clip:
                v = np.asarray(row['jerk_rad_s3'])
                top = info['top_jerk']
                xs = (np.arange(len(v))+1.5)/(FREE.stop-FREE.start-1)
                numbers = (f"{row['free_rms']:,.2f}",f"{row['free_peak']:,.1f}")
                notes = ('500 Hz',f"{row['peak_s']:.3f} s")
                dot = v.argmax()
            else:
                v = np.asarray(row['tail_N'])*1000
                top = info['top_N']*1000
                xs = np.arange(len(v))/len(v)
                numbers = (f"{1000*row['min_N']:.3f} mN",f"{row['wrist_mm']:.5f} mm")
                notes = (f"{row['min_time_s']:.5f} s",f"{row['wrist_time_s']:.3f} s")
                dot = v.argmin() if min(row['tail_N'])==row['min_N'] else None
            for u,number,note in zip((156,324),numbers,notes,strict=True):
                label(draw,x+u,y-13,number,22,color,True)
                label(draw,x+u,y+20,note,18,muted)
            for yy,tick in ((y-33,top),(y+33,0)):
                draw.line((x+560,yy,x+894,yy),fill='#425564')
                label(draw,x+550,yy,f'{tick:g}',15,muted,False,'rm')
            require(0.<=v.min()<=v.max()<=top and top>0., 'tail chart clipped')
            pts = np.rint(np.c_[x+560+334*xs,y+33-66*v/top]).astype(int).tolist()
            draw.line([tuple(t) for t in pts],fill=color,width=2)
            if dot is not None:
                u,h = pts[dot]
                draw.ellipse((u-4,h-4,u+4,h+4),fill=white)
        for u,text,anchor in ((560,'25.14 s' if clip else '−20 ms','lm'),
                              (894,'25.66 s' if clip else '剪断','rm')):
            label(draw,x+u,1003,text,17,muted,False,anchor)
    notes = (('下方视角隐藏桌面。最低张力从 13.56 s 统计至完全剪断前。白点标出末 20 ms 内的全局最低点。',
              '左腕与躯干间距取 20.00–21.40 s 的最小值。'),
             ('左手松卷后，取 25.14–25.66 s 内拇指、食指、中指的 13 个关节，按 500 Hz 计算角加加速度。',
              '曲线为各时刻最大绝对值，白点标出峰值。'))[clip]
    label(draw,40,1047,notes[0],21,muted)
    label(draw,1880,1047,notes[1],21,muted,False,'rm')
    return frame


def layout(base,clip,k,images,runs,info):
    out = base.copy()
    draw = ImageDraw.Draw(out)
    a,b = CLIPS[clip]
    label(draw,1880,54,f'片段 {clip+1} / 2       仿真时间   {k/100:.2f} s      /      0.25 倍速',
          26,white,False,'rm')
    draw.line((40,712,1880,712),fill='#33465b',width=5)
    u = 40+round(1840*(k-a)/(b-1-a))
    draw.line((40,712,u,712),fill=teal,width=5)
    for i,(im,z) in enumerate(zip(images,runs,strict=True)):
        x = 40+928*i
        out.paste(im,(x,156))
        if clip:
            msg = f"左手三指持卷法向力之和    {z['fn'][k*5,3:].sum():.2f} N"
        else:
            msg = f"右手持剪    /    已切开   {int(z['logkey'][k*5,2])} / 11 列"
        label(draw,x+912,122,msg,23,white,False,'rm')
        for n,row in enumerate(info[ROLES[i]]):
            stop = row['cut_s']
            lo,hi = info['free_window_s'] if clip else (stop-.020,stop)
            if lo <= k/100 < hi:
                px = x+560+round(334*(k/100-lo)/(hi-lo))
                y = 823+n*113
                draw.line((px,y-40,px,y+40),fill=white,width=2)
    return out


def sample(rgb):
    return np.stack([rgb[156:696:5,x:x+912:5] for x in (40,968)])


def validate(dest,expected):
    item, = json.loads((dest/QA).read_text(encoding='utf-8'))
    require(all(item[k]==v for k,v in expected.items()) and item['sha256']==sha(dest/FILE)
            and item['min_panel_mean']>40. and item['min_panel_std']>10.
            and all(item[role+'_matches']==225 and 0.<=item[role+'_max_mae']<9. for role in ROLES),
            'tail verification')
    print(FILE,'225 before + 225 after frames verified')


def verify(key, *, compare=comparison, wrist_check=check):
    validate(ROOT/(key+'_verified'),metadata(key,compare=compare,wrist_check=wrist_check))


def run(key, *, compare=comparison, wrist_check=check):
    dest = ROOT/(key+'_verified')
    dest.mkdir(exist_ok=True)
    info = metadata(key,compare=compare,wrist_check=wrist_check)
    runs = [trajectory(name,info[role][0]) for name,role in zip((info['baseline'],key),ROLES,strict=True)]
    path = dest/FILE
    writer = ff.write_frames(str(path),(1920,1080),fps=25,codec='libx264',macro_block_size=1,
            output_params=['-crf','15','-preset','fast','-threads','4','-movflags','+faststart'],
            ffmpeg_log_level='error')
    writer.send(None)
    targets = []
    try:
        with mj.Renderer(m,height=PANE[1],width=PANE[0],max_geom=3000) as renderer:
            for clip,limits in enumerate(CLIPS):
                cam = camera(*CAMS[clip])
                base = panels(info,clip)
                for k in range(*limits):
                    images = [view(renderer,z,k*5,cam) for z in runs]
                    targets.append(np.stack([np.asarray(im)[::5,::5] for im in images]))
                    frame = layout(base,clip,k,images,runs,info)
                    if k in (2025,2059,2060,2089,2415,2460,2510,2530,2560):
                        frame.resize((1440,810),Image.Resampling.LANCZOS).save(
                            dest/f'tail{k}.jpg',quality=95)
                    writer.send(frame.tobytes())
    finally:
        writer.close()
    item = video(path,len(TICKS))
    stream = ff.read_frames(str(path),pix_fmt='rgb24')
    errors = []
    try:
        next(stream)
        for data,target in zip(stream,targets,strict=True):
            actual = sample(np.frombuffer(data,np.uint8).reshape(1080,1920,3))
            errors.append(np.abs(actual.astype(float)-target).mean(axis=(1,2,3)))
    finally:
        stream.close()
    require(len(errors)==len(TICKS) and np.max(errors)<9. and
            all(item[k]==info[k] for k in item.keys()&info.keys()),'decoded tail replay')
    for i,role in enumerate(ROLES):
        item[role+'_matches'] = len(errors)
        item[role+'_max_mae'] = float(np.max(errors,axis=0)[i])
    item.update(info)
    (dest/QA).write_text(json.dumps([item],indent=2,allow_nan=False)+'\n')
    validate(dest,info)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('key')
    parser.add_argument('--verify-only',action='store_true')
    args = parser.parse_args()
    (verify if args.verify_only else run)(args.key)
