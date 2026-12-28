"""A fixed full-body camera and 500 Hz leg, pelvis and waist telemetry for Cedar."""
import argparse
from contextlib import ExitStack, closing
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw

import maple_body_movie as archive
from cove_rates import (FPS, LEFT, ROOT, SIZE, TOP, bg, camera, fingerprint, gold,
                        label, m, mj, muted, require, source_frames, teal, view, white)
from maple_body_movie import (BLUE, CHECKS, COUNT, FILE, FRAME, HUMAN, OVERHEAD, PANELS,
                              ROBOT_CHECKS, ROBOT_FILE, ROBOT_PANELS, SIZES, STILLS, TICKS,
                              caption, encoder, local_panels, products, record, reference_info,
                              samples, validate)
from wbc_view import d, qidx

# The left rear three-quarter view keeps both knees and both feet clear of the table.
PORTRAIT = (298.,-7.,1.98,.21,0.,.663)
KNEES = ('left_knee_joint','right_knee_joint')
COLUMNS = ('waist_pitch_deg','left_knee_deg','right_knee_deg','waist_roll_deg',
           'waist_yaw_deg','left_foot_z_N','right_foot_z_N','pelvis_roll_deg','pelvis_dz_mm')
WIND = slice(2800,6800)


def body_signals(z,base=None):
    """Use measured world-frame pelvis rotation and the two joint states."""
    if base is None:
        base = archive.body_signals(z)
    q = z['body_q']
    require(np.max(np.abs(np.linalg.norm(q[:,3:7],axis=1)-1.)) < 1.e-7
            and q[:,3].min() > 0., 'invalid floating pelvis orientation')
    cols = [int(m.joint(name).qposadr[0]) for name in KNEES]
    # Match the body audit's x component of the rotation vector, including
    # near-identity quaternions. The neutral standing orientation is identity.
    length = np.linalg.norm(q[:,4:7],axis=1)
    angle = 2.*np.arctan2(length,q[:,3])
    scale = np.divide(angle,length,out=np.full_like(length,2.),where=length>0.)
    roll = np.rad2deg(q[:,4]*scale)
    return np.column_stack((base[:,0],np.rad2deg(q[:,cols]),base[:,3:],roll,
                            (q[:,2]-q[0,2])*1000.))


def motion_summary(series):
    """Keep every 500 Hz sample in each two-second segment, not just displayed frames."""
    require(series.shape == (16001,len(COLUMNS)) and np.isfinite(series).all(),'motion history')
    spans = []
    for start in range(WIND.start,WIND.stop,1000):
        window = series[start:start+1000]
        spans.append(dict(start_s=start/500., end_exclusive_s=(start+1000)/500.,
                          min=window.min(0).tolist(),max=window.max(0).tolist(),
                          samples=len(window),sha256=fingerprint(window)))
    return dict(columns=list(COLUMNS),hz=500,range_s=[5.60,13.60],end_exclusive=True,spans=spans,
                sha256=fingerprint(series[WIND]))


def prepare(key,compare,*,reference=True):
    z,info,base,poses = archive.prepare(key,compare,reference=reference)
    series = body_signals(z,base)
    info.update(full_body_camera=list(PORTRAIT),continuous_full_body=True,
                angle_joints=[archive.ANGLES[0],*KNEES,*archive.ANGLES[3:]],
                angle_limits_deg=[x[:5].tolist() for x in (series.min(0),series.max(0))],
                series_sha256=fingerprint(series),winding_motion=motion_summary(series))
    return z,info,series,poses


def plot(draw,x,y,values,colors,scale):
    """Draw at 500 Hz and use the same coordinates for the 25 Hz markers."""
    top = scale*np.ceil(max(scale,values.max())/scale)
    bottom = scale*np.floor(min(0.,values.min())/scale)
    h = 62
    a,b = (x+45+round(554*j/(len(values)-1)) for j in (WIND.start,WIND.stop))
    draw.rectangle((a,y,b,y+h),fill='#233e4e')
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
    label(draw,660,121,'全身侧后视',29,white,True)
    label(draw,1260,121,'固定机位   ·   0.25 ms',22,muted,False,'rm')
    label(draw,1284,121,'双手特写',29,white,True)
    label(draw,36,696,'膝关节角度',24,white,True)
    label(draw,36,844,'腰部角度',24,white,True)
    label(draw,1284,696,'足底竖直支撑力',24,white,True)
    draw.line((36,665,636,665),fill='#34495a',width=2)
    draw.line((1284,665,1884,665),fill='#34495a',width=2)
    charts = [plot(draw,36,737,series[:,1:3],(teal,BLUE),5.),
              plot(draw,36,884,series[:,[3,4,0]],(teal,BLUE,gold),2.),
              plot(draw,1284,737,series[:,5:7],(teal,BLUE),50.)]
    label(draw,1284,844,'当前动作',24,white,True)
    draw.line((1284,887,1884,887),fill='#34495a',width=2)
    footer = ('真人只覆盖绕带阶段，已有底层。仿真从裸前臂开始，前臂位置固定。' if reference
              else '三个机位均来自同一次仿真。绕带从裸前臂开始，前臂位置固定。')
    label(draw,36,1044,footer,22,muted)
    draw.rectangle((1198,1033,1220,1055),fill='#233e4e')
    label(draw,1234,1044,'绕带时段     /     全身状态采样   500 Hz',21,muted)
    label(draw,1884,1044,'未经实机验证',22,muted,False,'rm')
    return layer,charts


def layout(i,panels,base,info,z,series):
    layer,charts = base
    frame = layer.copy()
    draw = ImageDraw.Draw(frame)
    label(draw,1884,56,f'原速     /     {i/FPS:05.2f}  /  32.00 s',27,white,True,'rm')
    reference = info['file'] == FILE
    if reference and i in HUMAN:
        label(draw,36,121,'真人示范',29,white,True)
        label(draw,636,121,f'有来医生   ·   01:{15+(i-HUMAN.start)/FPS:05.2f}',22,muted,False,'rm')
    else:
        label(draw,36,121,'双臂俯视',29,white,True)
        label(draw,636,121,'仿真扩展段' if reference else '固定机位',22,muted,False,'rm')
    roll_deg,dz = series[TICKS[i],7:]
    label(draw,36,632,'骨盆侧倾',22,muted)
    label(draw,167,632,f'{roll_deg:+z.2f}°',23,white,True)
    label(draw,350,632,'骨盆升降',22,muted)
    label(draw,636,632,f'{dz:+z.2f} mm',23,white,True,'rm')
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
    waist,left,right,roll,yaw,fz_l,fz_r = series[TICKS[i],:7]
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


def verify(key,*,compare,robot_only=False):
    _,info,_,_ = prepare(key,compare,reference=False)
    dest = ROOT/(key+'_verified')
    validate(dest,info)
    if not robot_only:
        validate(dest,reference_info(info))


def write_frame(writer,work,i,panels,base,info,z,series):
    frame = layout(i,panels,base,info,z,series)
    if i in STILLS:
        _,prefix,_,_ = products(info)
        frame.resize((1440,810),Image.Resampling.LANCZOS).save(
            work/f'{prefix}{i:03d}.jpg',quality=95)
    writer.send(frame.tobytes())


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
    from cedar_movie import comparison
    parser = argparse.ArgumentParser()
    parser.add_argument('key')
    parser.add_argument('--robot-only',action='store_true')
    parser.add_argument('--verify-only',action='store_true')
    args = parser.parse_args()
    (verify if args.verify_only else run)(args.key,compare=comparison,robot_only=args.robot_only)
