"""Check both image windows on every rendered frame before sharing the diagnostic."""
from pathlib import Path
import imageio_ffmpeg as ff
import hashlib,json,subprocess,sys
import numpy as np
base=Path(__file__).resolve().parents[2]/'outputs/video_retarget/dex'
def check(name):
    path=base/name
    r=ff.read_frames(str(path),pix_fmt='rgb24')
    meta=next(r)
    w,h=meta['size']
    assert meta['fps']==25 and w*9==16*h
    a=[]
    for data in r:
        rgb=np.frombuffer(data,'uint8').reshape(h,w,3)
        # Crop titles and graphs. Check the robot windows separately.
        x=rgb[int(.17*h):int(.72*h):5,::5,:]
        a.append([[float(y.mean()),float(y.std())] for y in np.array_split(x,2,axis=1)])
    v=np.asarray(a)
    assert len(v)==800 and v[:,:,0].min()>10 and v[:,:,1].min()>5
    return dict(file=name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),width=w,height=h,frames=len(v),fps=meta['fps'],
        min_rgb_mean_each_panel=v[:,:,0].min(0).tolist(),min_rgb_std_each_panel=v[:,:,1].min(0).tolist())
if __name__=='__main__':
    if len(sys.argv)>1:base=base/(sys.argv[1]+'_comparison')
    primary=check('hand_review.mp4')
    for crf in [22,24,26,28]:
        dst=base/'review_preview.mp4'
        subprocess.run([ff.get_ffmpeg_exe(),'-v','error','-y','-i',str(base/'hand_review.mp4'),'-an','-vf','scale=1280:720:flags=lanczos','-pix_fmt','yuv420p','-c:v','libx264','-crf',str(crf),'-movflags','+faststart','-threads','4',str(dst)],check=True)
        if dst.stat().st_size<6600000:break
    preview=check('review_preview.mp4')
    info=dict(full=primary,preview=preview)
    print(info)
    (base/'video_checks.json').write_text(json.dumps(info,indent=2))

