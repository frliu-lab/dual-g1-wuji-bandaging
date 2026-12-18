from pathlib import Path
import imageio_ffmpeg as ff
import numpy as np
from PIL import Image
import json,hashlib
from servo_movie import mj,m,view,cams,work as folder,z,pair,right_camera
out=Path(__file__).resolve().parents[2]/'outputs/video_retarget'
def decode(path):
    f=ff.read_frames(str(path))
    size=next(f)
    assert size['fps']==25
    for data in f:yield Image.frombytes('RGB',size['size'],data)
result={'trajectory_sha256':hashlib.sha256((folder/'main.npz').read_bytes()).hexdigest()}
renderer=mj.Renderer(m,height=672,width=912,max_geom=3000)
for name in ('Human_G1_Sharpa_servo','Sharpa_servo'):
    path=folder/(name+'.mp4')
    vid=decode(path)
    ref=decode(out/'forearm_spiral_75s_83s.mp4')
    diffs=[];std=[];motion=[];rerender=[]
    for k,img in enumerate(vid):
        assert img.size==(1920,1080)
        left=img.crop((40,163,952,835))
        if name.startswith('Human') and 140<=k<340:
            src=next(ref).crop((302,0,1279,720)).resize((912,672),Image.Resampling.LANCZOS)
            diffs.append(np.abs(np.array(left,dtype=np.float32)-np.array(src)).mean())
        right=np.asarray(img.crop((968,163,1880,835)).convert('L'),dtype=np.float32)
        if k in (0,42,108,139,140,186,240,327,339,340,410,463,510,514,515,516,545,603,677,708,740,799):
            expected=view(renderer,z,k*20,right_camera(k,not name.startswith('Human')))
            rerender.append(float(np.abs(right-np.asarray(expected.convert('L'),dtype=np.float32)).mean()))
        std.append(right.std())
        if 140<k<340:motion.append(np.abs(right-last).mean())
        last=right
    assert len(diffs)==(200 if name.startswith("Human") else 0)
    assert k==799 and min(std)>20 and min(motion)>.05
    result[name]=dict(frames=k+1,width=1920,height=1080,fps=25,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),min_right_panel_luma_std=float(min(std)),min_sync_panel_interframe_mean_abs_delta=float(min(motion)))
    result[name]['max_sampled_rerender_luma_mae']=max(rerender)
    assert max(rerender)<3
    if diffs:
        result[name]['max_corresponding_source_rgb_mae']=float(max(diffs))
        assert max(diffs)<6
renderer.close()
print(result)
(folder/'verification.json').write_text(json.dumps(result,indent=2))







