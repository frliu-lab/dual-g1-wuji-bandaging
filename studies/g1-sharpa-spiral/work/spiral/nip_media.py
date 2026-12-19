"""Check a local render and prepare the excerpt. The human source stays local."""
from pathlib import Path
import json,hashlib,sys,subprocess
import imageio_ffmpeg as ff
from PIL import Image
import numpy as np
from nip_release import load_pair

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def video(path,count,width=1920,height=1080,reference=None):
    v=ff.read_frames(str(path),pix_fmt='rgb24')
    meta=next(v)
    assert meta['fps']==25 and meta['size']==(width,height) and meta['codec']=='h264'
    levels=[]
    diffs=[]
    if reference:
        source=ff.read_frames(str(reference),pix_fmt='rgb24')
        ref=next(source)
        assert ref['fps']==25 and ref['size']==(1280,720)
    for k,data in enumerate(v):
        f=np.frombuffer(data,np.uint8).reshape(height,width,3)
        step=width/1920
        a=f[round(163*step):round(835*step):6,round(40*step):round(952*step):6]
        b=f[round(163*step):round(835*step):6,round(968*step):round(1880*step):6]
        levels.append([float(a.mean()),float(a.std()),float(b.mean()),float(b.std())])
        if reference and (count==200 or 140<=k<340):
            orig=Image.frombytes('RGB',(1280,720),next(source)).crop((302,0,1279,720)).resize((912,672),Image.Resampling.LANCZOS)
            diffs.append(np.abs(np.asarray(orig)[::6,::6].astype(float)-a).mean())
    if reference:
        assert next(source,None) is None and len(diffs)==200 and max(diffs)<9
    assert len(levels)==count and np.isfinite(levels).all()
    m=np.min(levels,axis=0)
    assert min(m[0],m[2])>35 and min(m[1],m[3])>12
    return dict(file=path.name,sha256=digest(path),frames=len(levels),fps=25,size=[width,height],
                min_panel_mean=float(min(m[0],m[2])),min_panel_std=float(min(m[1],m[3])),
                source_matches=len(diffs),worst_source_frame_mae=float(max(diffs)) if diffs else None)

def main(key,detail):
    folder,_,_=load_pair(key)
    src=folder.parents[1]/'forearm_spiral_75s_83s.mp4'
    def encode(movie,dst,args):
        subprocess.run([ff.get_ffmpeg_exe(),'-y','-loglevel','error','-i',str(movie),'-an',*args,
            '-pix_fmt','yuv420p','-vcodec','libx264','-preset','fast','-threads','5','-movflags','+faststart',str(dst)],check=True)
    if detail:
        movie=folder/'Sharpa_WBC.mp4'
        dst=folder/'G1_Sharpa_spiral.mp4'
        encode(movie,dst,['-vf','scale=960:540:flags=lanczos','-crf','25'])
        data=[video(movie,800),video(dst,800,960,540)]
    else:
        movie=folder/'Human_G1_Sharpa_WBC.mp4'
        dst=folder/'Human_G1_Sharpa_sync_8s.mp4'
        encode(movie,dst,['-vf','trim=start_frame=140:end_frame=340,setpts=N/(25*TB)','-r','25','-fps_mode','cfr','-crf','16'])
        data=[video(movie,800,reference=src),video(dst,200,reference=src)]
    print(data,flush=True)
    (folder/('robot_checks.json' if detail else 'sync_checks.json')).write_text(json.dumps(data,indent=2))
if __name__=='__main__':main(sys.argv[1],'--detail' in sys.argv)

