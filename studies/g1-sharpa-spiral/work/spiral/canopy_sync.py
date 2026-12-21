"""Fourth transfer, local-only fourfold slow motion. A 25 Hz source and 100 Hz simulated frames."""
import json
import sys
import numpy as np
from settle_movie import Image, ImageDraw, bg, camera, ff, gold, label, m, mj, muted, teal, view, white
from nip_release import load_pair,require
from nip_media import video,digest
from settle_palm import check
from handoff_evidence import ROOT
from catch_evidence import WINDOW, fourth

BASE="piersky1"
START,END=1144,1304  # elapsed centiseconds in the simulation


def source(frame):
    return Image.frombytes('RGB',(1280,720),frame).crop((302,0,1279,720)).resize(
        (912,672),Image.Resampling.LANCZOS)


def human(path):
    stream=ff.read_frames(str(path),pix_fmt='rgb24')
    try:
        meta=next(stream)
        require(meta['fps']==25 and meta['size']==(1280,720),'reference rate')
        frames=[source(rgb) for k,rgb in enumerate(stream) if START <= 560+4*k < END]
        require(len(frames)==40 and (START-560)%4==(END-560)%4==0, 'source frames')
        return frames
    finally:
        stream.close()


def layout(k,ref,sim,loads,tension,bounds,rms):
    frame=Image.new('RGB',(1920,1080),bg)
    draw=ImageDraw.Draw(frame)
    draw.rectangle((40,34,47,81),fill=teal)
    label(draw,70,55,'第四次交接',43,white,True)
    label(draw,359,57,'右手递卷，左手接稳后继续绕带',30,muted)
    label(draw,1880,56,f'仿真时间   {k/100:05.2f} s       /       0.25 倍速',29,white,False,'rm')
    label(draw,40,125,'真人示范',31,white,True)
    label(draw,952,125,'有来医生    ·    原片 25 帧/秒',23,muted,False,'rm')
    label(draw,968,125,'G1  ×  Sharpa',31,teal,True)
    label(draw,1880,125,'画面步长 0.50 ms    ·    绿色表示指腹受力',23,muted,False,'rm')
    frame.paste(ref,(40,163))
    frame.paste(sim,(968,163))
    # Report both hands on the same vertical force scale. The current sample
    # is taken directly from the physics trace, not differentiated from film.
    def xp(t):
        return 572+round((t-START/100)*900/((END-START)/100))
    l,r=map(xp,bounds)
    draw.rectangle((l,862,r,997),fill='#253f52')
    for i in range(3):
        y=989-56*i
        draw.line((572,y,1472,y),fill='#405165')
        label(draw,550,y,str(i*10),18,muted,False,'rm')
    label(draw,40,878,'仿真三指法向力之和',24,muted)
    for index,text,color in ((0,'右手',teal),(1,'左手',gold)):
        y=931+index*49
        label(draw,40,y,text,28,color,True)
        label(draw,395,y,f'{loads[k*5,index]:.2f} N',30,color,True,'rm')
        pts=[(xp(j/500),989-round(5.6*loads[j,index])) for j in range(START*5,END*5)]
        draw.line(pts,fill=color,width=4)
    x=xp(k/100)
    draw.line((x,852,x,1002),fill=white,width=3)
    for i in range(5):
        t=START/100+i*.4
        label(draw,xp(t),1020,f'{t:.2f} s',19,muted,False,'mm')
    label(draw,1555,878,'仿真绷带张力',24,muted)
    label(draw,1555,937,f'{tension:.3f} N',34,white,True)
    label(draw,1555,995,'阴影表示双手共同持卷',22,muted)
    label(draw,40,1047,'真人按原帧慢放，机器人以每秒 100 个仿真时刻回放。',20,muted)
    label(draw,1880,1047,
          f'第四次交接   左手角加加速度 RMS    0.50 ms   {rms[0]:.2f}    /    0.25 ms   {rms[1]:.2f} rad/s³',
          20,white,False,'rm')
    return frame


def native_rms(z, pair, hz):
    """Validate both native-rate handoff summaries against the joint traces."""
    require(float(z['dt'])==1./hz, 'solver rate')
    raw=z['fourth_left']
    np.testing.assert_array_equal(raw[::hz//500],z['q'][5840:6360,36:58])
    value=fourth(raw,hz)['rms']
    np.testing.assert_allclose(value,pair['after_native']['rms'],rtol=1.e-11)
    return value


def run(key):
    report=json.loads((ROOT/(key+'_canopy.json')).read_text())
    require(key!=BASE and report['baseline']==BASE and report['case']==key and report['passed'] and len(report['pairs'])==2,'paired release')
    dest,a,z=load_pair(key)
    for i,pair in enumerate(report['pairs']):
        require(pair['gates'] and all(pair['gates'].values()) and pair['dt_ms']==(.5,.25)[i], 'failed validation')
        check(key+('Half' if i else ''),pair['after']['sha256'])
    require(a['main']['sha256']==report['pairs'][0]['after']['sha256'],'movie fingerprint')
    fine=ROOT/(key+'Half.npz')
    require(digest(fine)==report['pairs'][1]['after']['sha256'],'fine fingerprint')
    with np.load(fine, allow_pickle=False) as zfine:
        rms=[native_rms(z,report['pairs'][0],2000),native_rms(zfine,report['pairs'][1],4000)]
    # Match the primary run's original 2000 Hz tension trace.
    require(abs(z['force_stats'][:,1].min()-report['pairs'][0]['after']['min_N'])<1.e-10,
            'winding minimum')
    ref=human(dest.parents[1]/'forearm_spiral_75s_83s.mp4')
    path=dest/'Human_G1_Sharpa_transfer.mp4'
    bounds=a['main']['overlaps_s'][3]
    require(START/100<=bounds[0]<bounds[1]<=END/100, 'fourth overlap')
    require(float(z['dt'])==.0005 and
            np.allclose(z['force_stats'][(START-560)*20:(END-560)*20:20,0],
                        np.arange(START,END)/100, atol=1.e-9, rtol=0.), 'tension clock')
    loads=z['fn'].reshape(-1,2,3).sum(2)
    writer=ff.write_frames(str(path),(1920,1080),fps=25,codec='libx264',macro_block_size=1,
                           output_params=['-crf','15','-preset','fast','-threads','4','-movflags','+faststart'],
                           ffmpeg_log_level='error')
    writer.send(None)
    try:
        with mj.Renderer(m,height=672,width=912,max_geom=3000) as renderer:
            for k in range(START,END):
                j=k*5
                center=z['logkey'][j,3:6]+.026*z['axis'][j]+[0.,0.,.003]
                cam=camera(222,41,.456,center)
                sim=view(renderer,z,j,cam)
                frame=layout(k,ref[(k-START)//4],sim,loads,z['force_stats'][(k-560)*20,1],bounds,rms)
                if k in (1168,1195,1214,1251):
                    frame.resize((1152,648)).save(dest/f'transfer{k}.jpg',quality=95)
                writer.send(frame.tobytes())
    finally:
        writer.close()
    record=video(path,END-START)
    refs=ff.read_frames(str(path),pix_fmt='rgb24')
    next(refs)
    err=[]
    for j,data in enumerate(refs):
        actual=np.frombuffer(data,np.uint8).reshape(1080,1920,3)[163:835:5,40:952:5]
        expected=np.asarray(ref[j//4])[::5,::5]
        err.append(float(np.abs(expected.astype(float)-actual).mean()))
    require(len(err)==160 and max(err)<9 and record['sha256']==digest(path),'sync mismatch')
    record.update(source_matches=len(err),worst_source_frame_mae=max(err),distinct_reference_frames=40,
                  source_range_s=[80.84,82.44],simulation_range_s=[11.44,13.04],speed=.25,
                  reference_frame_range=[146,186],transfer_number=4,
                  simulation_sha256=a['main']['sha256'],shared_load_s=bounds,
                  fine_sha256=report['pairs'][1]['after']['sha256'],
                  jerk_window_s=WINDOW,jerk_hz=[2000,4000],left_finger_rms_rad_s3=rms)
    print(record)
    (dest/'transfer_checks.json').write_text(json.dumps([record],indent=2))

if __name__=='__main__':
    run(sys.argv[1])
