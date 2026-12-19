"""Joint and axial offset close-ups at quarter speed. No time warp or frame smoothing."""
import os,sys,json,subprocess
os.environ['NIP_VIEW_SUBDIVISIONS']='4'
from wbc_view import *
from nip_release import load_pair,require
from nip_media import video
from silk_movie import pane

def offset(z):
    return abs(1000*z['h'][:,1]+29.)
def thumb(z):
    return np.degrees(z['q'][:,9])
def index(z):
    return np.degrees(z['q'][:,43])

def run(key):
    folder,_,new=load_pair(key)
    prior,_,old=load_pair('braid3')
    rep=json.loads((folder.parent/(key+'_axial.json')).read_text())
    for p,z in zip((rep['pairs'][0]['before'],rep['pairs'][0]['after']),('braid3',key)):
        require(rep['passed'] and p['sha256']==json.loads((folder.parent/(z+'_record.json')).read_text())['cases'][0]['sha256'],'release')
    shots=[
     (6.18,6.97,index,'左食指近端指间关节屈曲角','°','右手接卷，左食指逐渐松开','第一次交接','观察食指伸展时的节奏',226,-24,.397,[.30,.01,1.101]),
     (10.12,11.68,offset,'右食指沿卷轴方向的偏移量','mm','左手离卷后，右手继续绕带','第三次交接','两栏从同一视角跟随卷心，轴向偏移相对于目标接触位置',160,-26,.41,None),
     (26.04,26.92,thumb,'右拇指掌指关节屈曲角','°','右拇指展开并靠近带尾','末端按压','观察拇指如何提前减速',302,48,.38,[.280,-.034,.92])]
    dest=folder/'Sharpa_grip_release.mp4'
    writer=ff.write_frames(str(dest),(1920,1080),fps=25,codec='libx264',macro_block_size=1,
        output_params=['-crf','16','-preset','fast','-movflags','+faststart','-threads','4'],ffmpeg_log_level='error')
    writer.send(None)
    cnt=0
    with mj.Renderer(m,height=650,width=912,max_geom=3000) as r:
        for i,(a,b,fn,metric,unit,headline,stage,sub,az,el,dist,pos) in enumerate(shots):
            curves=[fn(s) for s in (old,new)]
            hi=max(np.max(y[round(a*500):round(b*500)]) for y in curves)*1.05
            for k in range(round(a*100),round(b*100)):
                j=k*5
                center=pos if pos is not None else old['logkey'][j,3:6]
                cam=camera(az,el,dist,center)
                images=[view(r,z,j,cam) for z in (old,new)]
                img=pane(i,k/100,j,images,stage,curves,metric,unit,headline,(a,b),hi,sub)
                if k in (630,650,1018,1061,1095,1162,2644,2658):
                    img.resize((1152,648)).save(folder/f'grip{k}.jpg',quality=95)
                writer.send(img.tobytes())
                cnt+=1
    writer.close()
    small=folder/'Grip.mp4'
    subprocess.run([ff.get_ffmpeg_exe(),'-y','-loglevel','error','-i',str(dest),'-an','-vf','scale=960:540:flags=lanczos',
                    '-crf','22','-pix_fmt','yuv420p','-vcodec','libx264','-preset','fast','-threads','4','-movflags','+faststart',str(small)],check=True)
    evidence=dict(clips=[[a,b] for a,b,*_ in shots],baseline='braid3',trial=key,
                  files=[video(dest,cnt),video(small,cnt,960,540)])
    (folder/'grip_checks.json').write_text(json.dumps(evidence,indent=2))
    print(evidence)
if __name__=='__main__':run(sys.argv[1])
