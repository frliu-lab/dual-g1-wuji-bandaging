from pathlib import Path
import imageio_ffmpeg as ff
import numpy as np
from PIL import Image
import json,hashlib
from cloth_movie import mj,m,view,cams,folder,z
out=Path(__file__).resolve().parents[2]/'outputs/video_retarget'
def decode(path):
    f=ff.read_frames(str(path))
    size=next(f)
    assert size['fps']==25
    for data in f:yield Image.frombytes('RGB',size['size'],data)
result={'trajectory_sha256':hashlib.sha256((folder/'wrap3.npz').read_bytes()).hexdigest()}
renderer=mj.Renderer(m,height=672,width=912,max_geom=3000)
for name in ('Human_G1_Sharpa_cloth','Sharpa_cloth_detail'):
    path=folder/(name+'.mp4')
    vid=decode(path)
    ref=decode(out/'forearm_spiral_75s_83s.mp4')
    diffs=[];std=[];motion=[];rerender=[]
    for k,img in enumerate(vid):
        assert img.size==(1920,1080)
        left=img.crop((40,163,952,835))
        if name.startswith('Human') and k<200:
            src=next(ref).crop((302,0,1279,720)).resize((912,672),Image.Resampling.LANCZOS)
            diffs.append(np.abs(np.array(left,dtype=np.float32)-np.array(src)).mean())
        right=np.asarray(img.crop((968,163,1880,835)).convert('L'),dtype=np.float32)
        if k in (11,16,64,111,112,128,159,199,215,244,279):
            expected=view(renderer,z,k*20,cams[5 if k>=200 else 0 if name.startswith('Human') else 1])
            rerender.append(float(np.abs(right-np.asarray(expected.convert('L'),dtype=np.float32)).mean()))
        std.append(right.std())
        if 0<k<200:motion.append(np.abs(right-last).mean())
        last=right
    assert k==279 and min(std)>20 and min(motion)>.05
    result[name]=dict(frames=k+1,width=1920,height=1080,fps=25,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),min_right_panel_luma_std=float(min(std)),min_sync_panel_interframe_mean_abs_delta=float(min(motion)))
    result[name]['max_sampled_rerender_luma_mae']=max(rerender)
    assert max(rerender)<3
    if diffs:
        result[name]['max_corresponding_source_rgb_mae']=float(max(diffs))
        assert max(diffs)<6
renderer.close()
print(result)
(folder/'verification.json').write_text(json.dumps(result,indent=2))



