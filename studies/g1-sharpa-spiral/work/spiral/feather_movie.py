"""Matched 100 Hz quarter-speed handoffs, two raw-solver signal overlays."""
import os,sys,json,subprocess
os.environ['NIP_VIEW_SUBDIVISIONS']='4'
from wbc_view import *
from nip_release import load_pair,require
from nip_media import video

shots=[(608,688,226,-24,.351),(762,842,193,63,.410),
       (1008,1088,226,-24,.351),(1160,1264,193,63,.410),(2390,2460,215,-27,.405)]

def panel(t,i,views,curves):
    img=Image.new('RGB',(1920,1080),bg)
    dr=ImageDraw.Draw(img)
    dr.rectangle([40,34,47,78],fill=teal)
    label(dr,66,53,('放下余卷' if i==4 else f'第{"一二三四"[i]}次交接'),40,white,True)
    label(dr,360,54,('左手扶正余卷，三指逐渐卸力' if i==4 else ('右手接卷，左食指卸力后撤','左手接卷，右手逐渐松开')[i%2]),28,muted)
    label(dr,1880,54,f'仿真时间  {t:.2f} s      /      0.25 倍速',27,white,False,'rm')
    for side,(im,col,(time,path,force,lo)) in enumerate(zip(views,(gold,teal),curves)):
        x=40+side*928
        label(dr,x,121,['调整前','调整后'][side],31,col,True)
        label(dr,x+910,121,(f'松指前卷轴倾角   {lo:.2f}°' if i==4 else f'本段最低张力   {lo:.3f} N'),25,white,False,'rm')
        img.paste(im,(x,156))
        a,b=shots[i][:2]
        def xp(s):return x+400+round((s*100-a)*500/(b-a))
        rows=[(825,'左食指累计滑移','mm',path,3.),(931,'卷端张力','N',force,.85)]
        if i==4:rows=[(825,'卷轴倾角','°',path,3.5),(931,'三指法向力之和','N',force,13.)]
        for row,(y,title,unit,series,limit) in enumerate(rows):
            dr.rounded_rectangle((x,y-46,x+912,y+46),6,fill='#152939')
            label(dr,x+17,y,title,23,muted)
            v=float(np.interp(t,time,series))
            label(dr,x+374,y,f'{v:.3f} {unit}',25,col,True,'rm')
            def yp(v):return y+37-round(v*74/limit)
            dr.line([x+400,y+37,x+900,y+37],fill='#355067',width=1)
            if row and i!=4:dr.line([x+400,yp(.05),x+900,yp(.05)],fill='#dd7c7a',width=2)
            dr.line([(xp(s),yp(u)) for s,u in zip(time,series)],fill=col,width=3)
            px,py=xp(t),yp(v)
            dr.line([px,y-42,px,y+42],fill=white,width=2)
            dr.ellipse((px-5,py-5,px+5,py+5),fill=white)
    sub='卷轴倾角相对桌面法线。松指前读数取 24.08 秒，绿指腹表示接触受力。' if i==4 else '从绕带开始累计受力轴向滑移。红线为仿真下限 0.05 N，左右两栏同一量程。'
    label(dr,40,1025,sub,23,white)
    label(dr,1880,1025,'G1   ×   Sharpa Wave    /    步长 0.50 ms',23,muted,False,'rm')
    return img

def run(key):
    root,_,new=load_pair(key)
    _,_,old=load_pair('calm1')
    rep=json.loads((root.parent/(key+'_feather.json')).read_text())
    require(rep['case']==key and rep['passed'] and len(rep['pairs'])==2,'hand comparison')
    for j,rec in enumerate(rep['pairs']):
        for name,which in [('calm1','before'),(key,'after')]:
            require(rec[which]['sha256']==json.loads((root.parent/(name+'_record.json')).read_text())['cases'][j]['sha256'],'pair')
    dest=root/'Sharpa_grip_release.mp4'
    writer=ff.write_frames(str(dest),(1920,1080),fps=25,codec='libx264',macro_block_size=1,
        output_params=['-crf','16','-preset','fast','-movflags','+faststart','-threads','4'],ffmpeg_log_level='error')
    writer.send(None)
    cnt=0
    with mj.Renderer(m,height=610,width=912,max_geom=3000) as r:
        for i,(a,b,az,el,dist) in enumerate(shots):
            series=[]
            for data in (old,new):
                if i==4:
                    ticks=np.arange(5*a,5*b)
                    tilt=np.degrees(np.arccos(np.clip(data['axis'][ticks,2],-1,1)))
                    load=data['fn'][ticks,3:].sum(1)
                    require(tilt.max()<3.5 and load.max()<13.,'table plot bounds')
                    series.append((ticks/500,tilt,load,tilt[12040-5*a]))
                    continue
                f=data['force_stats']
                path=np.cumsum(data['slip_log'][:,0,4])
                p=(f[:,0]>=a/100)&(f[:,0]<b/100)
                require(path[-1]<3. and f[p,1].max()<=.85 and f[p,1].min()>0.,'plot bounds')
                series.append((f[p,0],path[p],f[p,1],f[p,1].min()))
            for k in range(a,b):
                j=k*5
                cam=camera(az,el,dist,[.32,.178,.805] if i==4 else old['logkey'][j,3:6])
                images=[view(r,z,j,cam) for z in (old,new)]
                frame=panel(k*.01,i,images,series)
                if k in (619,645,657,785,791,819,1045,1056,1192,1225,1238,2408,2424):
                    frame.resize((1152,648)).save(root/f'grip{k}.jpg',quality=95)
                writer.send(frame.tobytes())
                cnt+=1
    writer.close()
    small=root/'Grip.mp4'
    subprocess.run([ff.get_ffmpeg_exe(),'-y','-loglevel','error','-i',str(dest),'-an','-vf','scale=960:540:flags=lanczos',
                    '-crf','22','-pix_fmt','yuv420p','-vcodec','libx264','-preset','fast','-threads','4','-movflags','+faststart',str(small)],check=True)
    evidence=dict(clips=[[a/100,b/100] for a,b,*_ in shots],baseline='calm1',trial=key,
                  files=[video(dest,cnt),video(small,cnt,960,540)])
    (root/'grip_checks.json').write_text(json.dumps(evidence,indent=2))
    print(evidence)

if __name__=='__main__':run(sys.argv[1])

