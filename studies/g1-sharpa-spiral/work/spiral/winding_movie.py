"""Fourth handoff at quarter speed. Both views use the same camera path."""
import os,sys,json,subprocess
os.environ['NIP_VIEW_SUBDIVISIONS']='4'
import numpy as np
from wbc_view import *
from nip_release import load_pair,require
from winding_check import verify
from nip_media import video

FIRST,LAST=1150,1280
def frame(t,j,views,logs,scales):
    img=Image.new("RGB",(1920,1080),bg)
    dr=ImageDraw.Draw(img)
    dr.rectangle([40,32,47,77],fill=teal)
    label(dr,69,51,"第四次交接",40,white,True)
    label(dr,323,54,"右手送卷     /     左手接稳",28,muted)
    label(dr,1880,54,f"仿真时间  {t:.2f} s      ·      0.25 倍速",26,white,False,'rm')
    for i,(im,col,z) in enumerate(zip(views,(gold,teal),logs)):
        x=40+i*928
        label(dr,x,122,('调整前','调整后')[i],31,col,True)
        min_n=float(z['sense'][j,3:].min())
        label(dr,x+908,122,f"左手三指中最小触觉读数    {min_n:.2f} N",24,white,False,'rm')
        img.paste(im,(x,160))
        label(dr,x,813,"卷端张力",26,muted)
        label(dr,x+143,813,f"{z['tension'][j]:.3f} N",29,col,True)
        label(dr,x+910,813,f"绕带全程最低   {scales[i][1]:.4f} N",25,col,True,'rm')
        xx=lambda u:x+85+int(round((u-FIRST*.01)*815/((LAST-FIRST)*.01)))
        yy=lambda v:978-int(round(v*195))
        dr.rounded_rectangle((x,846,x+912,1000),7,fill='#152939')
        for v in (0.,.30,.60):
            y=yy(v)
            label(dr,x+70,y,f'{v:.2f}',18,muted,False,'rm')
            dr.line((x+85,y,x+900,y),fill='#345063',width=2)
        dr.line((x+85,yy(.05),x+900,yy(.05)),fill='#bc7782',width=2)
        dr.line([(xx(u),yy(v)) for u,v in scales[i][0]],fill=col,width=3,joint='curve')
        xt,yt=xx(t),yy(z['tension'][j])
        dr.line([xt,850,xt,989],fill=white,width=2)
        dr.ellipse([xt-6,yt-6,xt+6,yt+6],fill=white)
    label(dr,40,1032,'两栏共用机位和时间轴。绿指腹表示受力，红线为本次设定的 0.05 N 张力下限。',23,white)
    label(dr,1880,1032,'单台 G1   ×   双 Sharpa    /    仿真',23,muted,False,'rm')
    return img

def run(key):
    verify(key)
    root,_,test=load_pair(key)
    _,_,base=load_pair('drape2')
    logs=[base,test]
    scales=[]
    for z in logs:
        f=z['force_stats']
        seg=f[(f[:,0]>=FIRST*.01)&(f[:,0]<=LAST*.01),:2]
        require(seg[:,1].min()>0 and seg[:,1].max()<.665,'graph scale')
        scales.append((seg,f[:,1].min()))
    name='Sharpa_handoff'
    path=root/(name+'.mp4')
    writer=ff.write_frames(str(path),(1920,1080),fps=25,codec='libx264',macro_block_size=1,
        output_params=['-crf','16','-preset','fast','-movflags','+faststart','-threads','4'],ffmpeg_log_level='error')
    writer.send(None)
    with mj.Renderer(m,height=620,width=912,max_geom=3000) as r:
        for k in range(FIRST,LAST):
            j=k*5
            cam=camera(193,63,.431,base['logkey'][j,3:6])
            images=[view(r,z,j,cam) for z in logs]
            img=frame(.01*k,j,images,logs,scales)
            if k in (1150,1218,1242,1279):img.resize((1152,648)).save(root/(name+str(k)+'.jpg'),quality=95)
            writer.send(img.tobytes())
    writer.close()
    small=root/'Handoff.mp4'
    subprocess.run([ff.get_ffmpeg_exe(),'-y','-loglevel','error','-i',str(path),'-an','-vf','scale=960:540:flags=lanczos',
                    '-crf','23','-pix_fmt','yuv420p','-vcodec','libx264','-preset','fast','-threads','4','-movflags','+faststart',str(small)],check=True)
    data=dict(start_s=FIRST/100,end_exclusive_s=LAST/100,baseline='drape2',trial=key,
              files=[video(path,LAST-FIRST),video(small,LAST-FIRST,960,540)])
    (root/'handoff_checks.json').write_text(json.dumps(data,indent=2))
    print(data)
if __name__=='__main__':run(sys.argv[1])

