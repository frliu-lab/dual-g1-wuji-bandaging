"""Public, simulation-only replay and preview. Run after verifying the movies."""
from dynamic_movie import z,stats,work as folder,ff
import subprocess,hashlib,json
import numpy as np
verify=json.loads((folder/'verification.json').read_text())
assert verify['trajectory_sha256']==stats['nominal_sha256']
p=folder/'Sharpa_dynamic.mp4'
assert verify[p.stem]['sha256']==hashlib.sha256(p.read_bytes()).hexdigest()
target=folder/'robot_preview.mp4'
subprocess.run([ff.get_ffmpeg_exe(),'-v','error','-y','-i',str(p),'-an','-vf','scale=1280:720:flags=lanczos','-pix_fmt','yuv420p','-c:v','libx264','-crf','22','-movflags','+faststart',str(target)],check=True)
r=ff.read_frames(str(target))
meta=next(r)
assert meta['size']==(1280,720) and meta['fps']==25
assert sum(1 for _ in r)==800
fields='t x axis q fn ft tension paid angle grip h spin sense rack phi unwound logkey tool dynamics'.split()
data={key:z[key][:16000:20].astype('f') for key in fields}
data['rows']=z['rows'][:3200:4]
data['cut_time']=z['cut_time']
data['press']=z['press'][:3200:4]
data['bonds']=z['bonds'][:3200:4,:70].astype(np.int16)
n=int(data['rows'].max()+1)
data['web']=z['web'][:3200:4,:n].copy()
for i,k in enumerate(data['rows']):data['web'][i,k+1:]=np.nan
data['seam']=z['seam']
replay=folder/'replay.npz'
np.savez_compressed(replay,**data)
slow=folder/'Scissors_close.mp4'
grasp=folder/'Grasp_release.mp4'
for p in (target,replay,slow,grasp):
    print(p.name,p.stat().st_size)
    verify[p.name]=dict(sha256=hashlib.sha256(p.read_bytes()).hexdigest(),frames=330 if p==slow else 247 if p==grasp else 800,fps=25)
(folder/'verification.json').write_text(json.dumps(verify,indent=2))



from tool_audit import clearance
normal=z['dynamics'][:,13:16]
tangent=z['dynamics'][:,16:19]
keep=(z['t']>=10.5)&(z['t']<=19.1)
data=np.column_stack([z['t']+5.6,normal,tangent,z['dynamics'][:,22],np.rad2deg(z['tool'][:,12]),clearance(z['tool']),z['logkey'][:,2]])
csv=folder/'contacts.csv'
np.savetxt(csv,data[keep],fmt='%.6f',delimiter=',',comments='',header='elapsed_s,thumb_N,index_N,middle_N,thumb_tangent_N,index_tangent_N,middle_tangent_N,table_N,opening_deg,proxy_gap_mm,cut_columns')

