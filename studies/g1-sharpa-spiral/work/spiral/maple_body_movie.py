"""Local human comparison and shareable robot-only replay of the same 32 s fine run."""
import argparse
from contextlib import ExitStack, closing
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw

from cove_rates import (FPS, LEFT, ROOT, SIZE, SOURCES, TICKS as WIND_TICKS, TOP,
                        bg, camera, camera_path, check, digest, ff, fingerprint, gold,
                        label, m, mj, muted, require, signals, source_frames, teal, view, white)
from wbc_view import cams, d, home, qidx, refinement, upZ

FILE = 'Human_G1_Sharpa_body.mp4'
CHECKS = 'body_checks.json'
ROBOT_FILE = 'G1_Sharpa_body.mp4'
ROBOT_CHECKS = 'robot_body_checks.json'
STILLS = (0,162,299,515,684,735,799)
FRAME = (1920,1080)
COUNT = 32*FPS
TICKS = np.arange(COUNT)*(500//FPS)
HUMAN = range(140,340)
PANELS = ('overhead_or_reference','full_body','hands')
ROBOT_PANELS = ('overhead','full_body','hands')
SIZES = (SIZE,(600,800),SIZE)
PORTRAIT = (82.,-7.,1.94,.20,0.,.68)
OVERHEAD = (0.,-64.,1.,.24,0.,.924)
KEYS = ('dt','t','body_q','q','body_wrench','fn','force_stats','tension','uncut_projection',
        'phi','tool','x','axis','sense','logkey','floor_z','rows','web','refine','paid','dynamics')
BLUE = '#93beff'
ANGLES = ('waist_pitch_joint','left_shoulder_pitch_joint','right_shoulder_pitch_joint',
          'waist_roll_joint','waist_yaw_joint')
# Each close shot is synchronized to the fixed camera in the center. The overhead
# view only replaces the source outside the 200-frame human clip.
SHOTS = (
    (90, '左手取卷', (147,-14,.50,*(home+.07*upZ))),
    (140,'带头定位', (182,64,.43,.35,.02,.945)),
    (340,'螺旋绕带', None),
    (395,'留出裁切空间', (175,-13,.684,*cams[0].lookat)),
    (437,'右手取剪', (181,3,.41,.36,-.16,.785)),
    (476,'提剪转腕', None),
    (544,'裁切绷带', (183,60,.34,.32,-.089,.91)),
    (578,'收回剪刀', None),
    (599,'放回剪刀', (181,3,.41,.36,-.16,.785)),
    (625,'放下余卷', (215,-35,.57,.34,.12,.82)),
    (730,'压紧带尾', (171,82,.344,.33,-.011,.96)),
    (800,'松手后观察', (194,79,.365,.33,0.,.94)),
)


def camera_track(z, wind):
    stages, poses = [], []
    winding = camera_path(z)
    for i,j in enumerate(TICKS):
        _,title,pose = next(s for s in SHOTS if i < s[0])
        if i in HUMAN:
            title = wind['frame_stage'][i-HUMAN.start]
            pose = winding[i-HUMAN.start]
        elif pose is None:
            tool = z['tool'][j]
            target = tool[:3] + tool[3:12].reshape(3,3) @ [.048,-.072,0.]
            pose = (181,40,.32,*target)
        stages.append(title)
        poses.append(pose)
    return stages,np.asarray(poses)


def body_signals(z):
    """Reject a detached arm/hand replay even between the encoded frames."""
    body,force = z['body_q'],z['body_wrench']
    require(body.shape == (16001,80) and np.isfinite(body).all()
            and force.shape == (16001,2,6) and np.isfinite(force).all()
            and force[:,:,2].min() > 0., 'full body or foot wrench')
    np.testing.assert_allclose(z['t']+5.6,np.arange(len(body))/500.,rtol=0.,atol=1.e-9)
    np.testing.assert_array_equal(body[:,qidx],z['q'])
    np.testing.assert_array_equal(TICKS[HUMAN.start:HUMAN.stop],WIND_TICKS)
    cols = [int(m.joint(k).qposadr[0]) for k in ANGLES]
    angles = np.rad2deg(body[:,cols])
    return np.column_stack((angles,force[:,:,2]))


def describe(key, report, z, *, reference=True):
    pair = report['pairs'][1]
    wind,_ = signals(z,key+'Half',pair,4000)
    require(refinement == int(z['refine']) > 0, 'cloth resolution')
    series = body_signals(z)
    stages,poses = camera_track(z,wind)
    require(poses.shape == (COUNT,6) and np.isfinite(poses).all(), 'close camera')
    info = dict(trial=key, baseline=report['baseline'], file=ROBOT_FILE, frames=COUNT, fps=FPS, speed=1.,
                size=list(FRAME), simulation_range_s=[0.,32.], last_simulation_frame_s=31.96,
                displayed_dt_ms=.25, simulation_sha256=pair['after']['sha256'],
                body_hz=500, body_frame_indices=TICKS.tolist(), body_q_sha256=fingerprint(z['body_q']),
                body_frames_sha256=fingerprint(z['body_q'][TICKS]),
                arms_and_fingers_qpos=qidx.tolist(), winding=wind, stages=stages,
                panel_order=list(ROBOT_PANELS), panel_sizes=list(map(list,SIZES)), panel_x=list(LEFT),
                panel_y=TOP, full_body_camera=list(PORTRAIT), overhead_camera=list(OVERHEAD),
                detail_camera_sha256=fingerprint(poses), hidden_table_frames=np.flatnonzero(poses[:,1]>=22).tolist(),
                series_sha256=fingerprint(series), angle_joints=list(ANGLES),
                angle_limits_deg=[x[:5].tolist() for x in (series.min(0),series.max(0))],
                min_foot_z_N=series[:,5:].min(0).tolist())
    return (reference_info(info) if reference else info),series,poses


def reference_info(info):
    """The robot-only metadata and rendered panels never depend on the reference clip."""
    return dict(info, file=FILE, panel_order=list(PANELS), source_sha256=digest(SOURCES),
                source_range_s=[75.,83.], source_output_range=[HUMAN.start,HUMAN.stop],
                source_simulation_range_s=[5.6,13.6])


def prepare(key,compare,*,reference=True):
    report = compare(ROOT,key)
    name = key+'Half'
    sha = report['pairs'][1]['after']['sha256']
    check(name,sha)
    path = ROOT/(name+'.npz')
    require(digest(path) == sha,'full-body trial')
    with np.load(path,allow_pickle=False) as raw:
        z = {k:raw[k] for k in KEYS}
    return z,*describe(key,report,z,reference=reference)


def plot(draw,x,y,values,colors,scale):
    """Draw at 500 Hz and use the same coordinates for the 25 Hz markers."""
    top = scale*np.ceil(max(scale,values.max())/scale)
    bottom = scale*np.floor(min(0.,values.min())/scale)
    h = 62
    for v in {top,bottom,0.}:
        u = y+h-round(h*(v-bottom)/(top-bottom))
        draw.line((x+45,u,x+599,u),fill='#3e5367')
        label(draw,x+37,u,f'{v:g}',16,muted,False,'rm')
    abscissa = np.linspace(x+45,x+599,len(values))
    traces = []
    for row,color in zip(values.T,colors,strict=True):
        points = np.rint(np.c_[abscissa,y+h-h*(row-bottom)/(top-bottom)]).astype(int)
        draw.line(list(map(tuple,points.tolist())),fill=color,width=2)
        traces.append((points[TICKS],color))
    return traces


def chart(series,*,reference=True):
    layer = Image.new('RGB',FRAME,bg)
    draw = ImageDraw.Draw(layer)
    draw.rectangle((36,30,43,78),fill=teal)
    label(draw,68,53,'前臂螺旋包扎',42,white,True)
    label(draw,383,56,'单台 G1   ×   双 Sharpa Wave      /      全身与双手同步仿真',28,muted)
    label(draw,660,121,'全身侧视',29,white,True)
    label(draw,1260,121,'固定机位   ·   0.25 ms',22,muted,False,'rm')
    label(draw,1284,121,'双手特写',29,white,True)
    label(draw,36,696,'肩部俯仰角',24,white,True)
    label(draw,36,844,'腰部角度',24,white,True)
    label(draw,1284,696,'足底竖直支撑力',24,white,True)
    draw.line((36,665,636,665),fill='#34495a',width=2)
    draw.line((1284,665,1884,665),fill='#34495a',width=2)
    charts = [plot(draw,36,737,series[:,1:3],(teal,BLUE),30.),
              plot(draw,36,884,series[:,[3,4,0]],(teal,BLUE,gold),2.),
              plot(draw,1284,737,series[:,5:],(teal,BLUE),50.)]
    label(draw,1284,844,'当前动作',24,white,True)
    draw.line((1284,887,1884,887),fill='#34495a',width=2)
    footer = ('真人只覆盖绕带阶段，已有底层。仿真从裸前臂开始，前臂位置固定。' if reference
              else '三个机位均来自同一次仿真。绕带从裸前臂开始，前臂位置固定。')
    label(draw,36,1044,footer,22,muted)
    label(draw,1884,1044,'全身状态采样   500 Hz      /      未经实机验证',22,muted,False,'rm')
    return layer,charts


def caption(i,info,z):
    j = TICKS[i]
    if i in HUMAN:
        n = i-HUMAN.start
        wind = info['winding']
        return f"绕带 {wind['frame_turns'][n]:.2f} 圈     ·     卷端张力 {wind['frame_tension_N'][n]:.3f} N"
    if i < 395:
        return '绿色表示指腹受力，细绿线标出带头。' if i < 140 else '右手转向桌面，左手留出裁切空间。'
    if i < 599:
        return f"剪刃已切开 {int(z['logkey'][j,2])} / 11 列布料     ·     蓝线标出带尾"
    if i < 625:
        return '左手将余卷放回桌面。'
    if i < 730:
        return f"右拇指按压力   {z['logkey'][j,1]:.3f} N     ·     蓝线标出带尾"
    return '观察双手离开后带尾与布层的贴合。'


def layout(i,panels,base,info,z,series):
    layer,charts = base
    frame = layer.copy()
    draw = ImageDraw.Draw(frame)
    label(draw,1884,56,f'原速     /     {i/FPS:05.2f}  /  32.00 s',27,white,True,'rm')
    reference = info['file'] == FILE
    if reference and i in HUMAN:
        label(draw,36,121,'真人示范',29,white,True)
        label(draw,636,121,f'有来医生   ·   01:{15+(i-HUMAN.start)/FPS:05.2f}',22,muted,False,'rm')
        note = '真人与仿真同步绕带，动作起点不同。'
    else:
        label(draw,36,121,'双臂俯视',29,white,True)
        label(draw,636,121,'仿真扩展段' if reference else '固定机位',22,muted,False,'rm')
        note = '俯视与侧视使用同一时刻的全身姿态。'
        if 625<=i<730 and series[TICKS[i],0]>.2:
            note = '腰部随右手前倾，双脚保持支撑。'
        elif i>=730 and series[TICKS[625:730],0].max()>.2:
            note = '右手离开带尾，观察腰部恢复直立。'
    label(draw,36,632,note,22,muted)
    angle = '下方视角，隐藏桌面' if i in info['hidden_table_frames'] else '常规视角'
    label(draw,1884,121,angle,22,muted,False,'rm')
    label(draw,1284,632,caption(i,info,z),23,white)
    for x,size,img in zip(LEFT,SIZES,panels,strict=True):
        require(img.size == size and img.mode == 'RGB','body panel format')
        frame.paste(img,(x,TOP))
    for traces,y in zip(charts,(737,884,737),strict=True):
        now = traces[0][0][i,0]
        draw.line((now,y-6,now,y+68),fill='#b2c3d2',width=1)
        for points,color in traces:
            u,v = points[i]
            draw.ellipse((u-5,v-5,u+5,v+5),fill=color,outline=white,width=2)
    waist,left,right,roll,yaw,fz_l,fz_r = series[TICKS[i]]
    for x,a,b,unit,digits in ((636,left,right,'°',1),(1884,fz_l,fz_r,' N',1)):
        label(draw,x-194,696,f'左   {a:.{digits}f}{unit}',23,teal,True,'rm')
        label(draw,x,696,f'右   {b:.{digits}f}{unit}',23,BLUE,True,'rm')
    for x,title,val,color in ((302,'俯仰',waist,gold),(469,'侧倾',roll,teal),(636,'偏航',yaw,BLUE)):
        label(draw,x,844,f'{title}   {val if abs(val)>=.005 else 0.:.2f}°',20,color,True,'rm')
    label(draw,1884,844,info['stages'][i],29,teal,True,'rm')
    phases = ((0,'取卷'),(90,'定位'),(140,'绕带'),(340,'取剪'),(476,'裁切'),(544,'放回'),(625,'压紧'),(730,'松手'))
    for n,(start,title) in enumerate(phases):
        stop = phases[n+1][0] if n+1 < len(phases) else COUNT
        label(draw,1284+80*n,930,title,21,gold if start<=i<stop else muted,True)
    draw.line((36,990,1884,990),fill='#314557',width=6)
    draw.line((36,990,36+round(1848*(i+1)/COUNT),990),fill=teal,width=6)
    for start,_ in phases[1:]:
        x = 36+round(1848*start/COUNT)
        draw.line((x,984,x,996),fill=white,width=2)
    return frame


def panels_for_frame(i,z,pose,renderers):
    """Render all three robot views before drawing any local-only reference."""
    portrait,inset = renderers
    def robot(renderer,path):
        img = view(renderer,z,TICKS[i],camera(*path[:3],path[3:]))
        np.testing.assert_array_equal(d.qpos,z['body_q'][TICKS[i]])
        return img
    return robot(inset,OVERHEAD),robot(portrait,PORTRAIT),robot(inset,pose)


def local_panels(i,robot,source):
    # Construct a separate tuple so public and local targets cannot share a mutable slot.
    return (next(source),*robot[1:]) if i in HUMAN else robot


def decode(path,targets,names=PANELS):
    """Compare each panel to the correct raw image, not to the composite background."""
    stream = ff.read_frames(str(path),pix_fmt='rgb24')
    errors,levels = [],[]
    try:
        meta = next(stream)
        require(meta['codec']=='h264' and meta['fps']==FPS and meta['size']==FRAME,
                'body video encoding')
        for data,panels in zip(stream,targets,strict=True):
            rgb = np.frombuffer(data,np.uint8).reshape(*FRAME[::-1],3)
            decoded = [rgb[TOP:TOP+h:6,x:x+w:6] for x,(w,h) in zip(LEFT,SIZES,strict=True)]
            errors.append([np.abs(a.astype(float)-b).mean() for a,b in zip(panels,decoded,strict=True)])
            levels.append([(p.mean(),p.std()) for p in decoded])
    finally:
        stream.close()
    errors = np.asarray(errors)
    require(errors.shape==(COUNT,3) and errors.max()<9.,'body panel mismatch')
    low = np.min(levels,axis=0)
    return {role:dict(frames=COUNT,worst_frame_mae=float(errors[:,i].max()),
                      min_mean=float(low[i,0]),min_std=float(low[i,1]))
            for i,role in enumerate(names)}


def products(info):
    if info['file'] == ROBOT_FILE:
        return ROBOT_CHECKS,'robot_body',ROBOT_PANELS,0
    require(info['file'] == FILE,'unknown body movie')
    return CHECKS,'body',PANELS,len(HUMAN)


def validate(dest,expected):
    checks,_,panels,count = products(expected)
    item, = json.loads((dest/checks).read_text(encoding='utf-8'))
    require(set(item) == set(expected)|{'sha256','panels','source_matches','robot_matches'}
            and all(item[k] == v for k,v in expected.items())
            and digest(dest/expected['file']) == item['sha256']
            and set(item['panels']) == set(panels) and item['source_matches'] == count
            and item['robot_matches'] == 3*COUNT-count,'body replay metadata')
    for p in item['panels'].values():
        require(p['frames']==COUNT and 0.<=p['worst_frame_mae']<9. and p['min_mean']>40.
                and p['min_std']>10., 'body panel quality')
    print(expected['file'],f'verified {COUNT} full-body, {COUNT} hand, {COUNT-count} overhead '
          f'and {count} human frames')


def verify(key,*,compare,robot_only=False):
    _,info,_,_ = prepare(key,compare,reference=False)
    dest = ROOT/(key+'_verified')
    validate(dest,info)
    if not robot_only:
        validate(dest,reference_info(info))


def encoder(stack,path):
    writer = ff.write_frames(str(path),FRAME,fps=FPS,codec='libx264',macro_block_size=1,
                             ffmpeg_log_level='error',output_params=['-crf','15','-preset','fast',
                             '-threads','4','-movflags','+faststart'])
    stack.enter_context(closing(writer))
    writer.send(None)
    return writer


def write_frame(writer,work,i,panels,base,info,z,series):
    frame = layout(i,panels,base,info,z,series)
    if i in STILLS:
        _,prefix,_,_ = products(info)
        frame.resize((1440,810),Image.Resampling.LANCZOS).save(
            work/f'{prefix}{i:03d}.jpg',quality=95)
    writer.send(frame.tobytes())


def record(work,info,targets):
    """Finish the encoding and validate every panel before promoting the bytes."""
    checks,_,panels,count = products(info)
    path = work/info['file']
    results = decode(path,targets,panels)
    if count:
        require(digest(SOURCES)==info['source_sha256'],'changed reference')
    item = dict(**info,sha256=digest(path),panels=results,
                source_matches=count,robot_matches=3*COUNT-count)
    (work/checks).write_text(json.dumps([item],indent=2,allow_nan=False)+'\n',encoding='utf-8')
    validate(work,info)


def samples(panel):
    return np.asarray(panel)[::6,::6].copy()


def render(work,z,info,series,poses,*,robot_only):
    """Share the 2,400 rendered robot panels and only decode the human source locally."""
    require(info['file']==ROBOT_FILE and info['panel_order']==list(ROBOT_PANELS),'robot master')
    public_base = chart(series,reference=False)
    public_targets,local_targets = [],[]
    with ExitStack() as stack:
        public = encoder(stack,work/ROBOT_FILE)
        if not robot_only:
            local = encoder(stack,work/FILE)
            source = stack.enter_context(closing(source_frames()))
            local_info = reference_info(info)
            local_base = chart(series)
        portrait = stack.enter_context(mj.Renderer(m,height=800,width=600,max_geom=3000))
        inset = stack.enter_context(mj.Renderer(m,height=SIZE[1],width=SIZE[0],max_geom=3000))
        for i,pose in enumerate(poses):
            panels = panels_for_frame(i,z,pose,(portrait,inset))
            public_targets.append(tuple(samples(p) for p in panels))
            write_frame(public,work,i,panels,public_base,info,z,series)
            if not robot_only:
                comparison = local_panels(i,panels,source)
                row = public_targets[-1]
                if i in HUMAN:
                    row = (samples(comparison[0]),*row[1:])
                local_targets.append(row)
                write_frame(local,work,i,comparison,local_base,local_info,z,series)
        if not robot_only:
            require(next(source,None) is None,'additional reference frames')
    record(work,info,public_targets)
    if not robot_only:
        record(work,local_info,local_targets)


def run(key,*,compare,robot_only=False):
    z,info,series,poses = prepare(key,compare,reference=False)
    dest = ROOT/(key+'_verified')
    with TemporaryDirectory(dir=dest,prefix='body-') as tmp:
        work = Path(tmp)
        render(work,z,info,series,poses,robot_only=robot_only)
        # No encoder or metadata pass after hashing. Replace the validated bytes on
        # the same filesystem and recheck their final SHA-256 in the release folder.
        for path in work.iterdir():
            path.replace(dest/path.name)
    validate(dest,info)
    if not robot_only:
        validate(dest,reference_info(info))


if __name__ == '__main__':
    from maple_movie import comparison
    parser = argparse.ArgumentParser()
    parser.add_argument('key')
    parser.add_argument('--robot-only',action='store_true')
    parser.add_argument('--verify-only',action='store_true')
    args = parser.parse_args()
    (verify if args.verify_only else run)(args.key,compare=comparison,robot_only=args.robot_only)
