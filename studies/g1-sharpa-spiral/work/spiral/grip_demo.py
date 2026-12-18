"""Independent three-pad contact test. Same cutter and start state, different finger commands."""
from dynamic_movie import *
from drop_check import inputs,fk
from free_tool import Cutter
import tool_path as tp
def runs():
    pts,exact,opened=inputs()
    outdata=[]
    for q in (exact,opened):
        t,p,w=fk(pts[:3301],q[:3301],.0005)
        cutter=Cutter(.0005,tp.C0,tp.B0,p[0])
        v=cutter.batch(p,w,np.zeros((len(t),4)))
        ix=np.rint((z['t']-10)*2000).astype(int)
        ix=np.clip(ix,0,len(t)-1)
        u=z.copy()
        u['dynamics']=v[ix]
        u['tool']=v[ix,:14]
        u['q']=z['q'].copy()
        u['q'][:,:29]=q[np.clip(np.rint((z['t']-10)*1000).astype(int),0,3300)]
        outdata.append(u)
    return outdata
def render():
    original,opened=runs()
    path=work/'Grasp_release.mp4'
    writer=ff.write_frames(str(path),(1920,1080),fps=25,codec='libx264',macro_block_size=1,output_params=['-crf','16','-preset','fast','-movflags','+faststart','-threads','3'],ffmpeg_log_level='error')
    writer.send(None)
    ids=np.r_[np.arange(8420,9190,5),np.arange(9190,9376,2)]
    assert abs((original['tool'][9375,2]-opened['tool'][9375,2])*1000-117.747)<.1
    for j in ids:
        assert np.all((opened['q'][j]>=lo)&(opened['q'][j]<=hi))
    with mj.Renderer(m,height=672,width=912,max_geom=3000) as r:
        for j in ids:
            t=j/500
            img=Image.new('RGB',(1920,1080),bg)
            dr=ImageDraw.Draw(img)
            ratio='0.25' if j<9190 else '0.10'
            label(dr,40,57,'弹簧剪抓握  /  中途松指对照',40,white,True)
            label(dr,1880,57,f'仿真时刻   {t:.3f} s    /    {ratio} 倍速',28,teal,False,'rm')
            label(dr,40,125,'保持三指夹持',30,teal,True)
            label(dr,968,125,'取剪后提前松指',30,gold,True)
            phase=smooth5((t-17.16)/1.10)
            cam=camera(174,1,.425,[.36-.07*phase,-.165-.042*phase,.814+.027*phase])
            for x,state,col in [(40,original,teal),(968,opened,gold)]:
                img.paste(view(r,state,j,cam),(x,163))
                v=state['dynamics'][j]
                label(dr,x,886,'三指法向力之和',24,muted)
                label(dr,x+330,886,'桌面支撑力',24,muted)
                label(dr,x+635,886,'剪轴离桌高度',24,muted)
                label(dr,x,943,f'{v[13:16].sum():.2f} N',35,col,True)
                label(dr,x+330,943,f'{v[22]:.2f} N',35,white,True)
                label(dr,x+635,943,f'{(v[2]-.73)*1000:.1f} mm',35,white,True)
            label(dr,40,1030,'独立抓握测试   /   两组使用相同的剪刀动力学模型，右侧在提起后张开手指。',23,muted)
            diff=(original['tool'][j,2]-opened['tool'][j,2])*1000
            label(dr,1880,1030,f'剪轴高度差  {abs(diff):.1f} mm',28,white,True,'rm')
            if j in [8560,8830,9190,9374]:img.resize((1152,648)).save(work/f'grip{j}.jpg',quality=94)
            writer.send(img.tobytes())
    writer.close()
    frames=ff.read_frames(str(path))
    meta=next(frames)
    assert meta['size']==(1920,1080) and meta['fps']==25
    checks=[]
    for frame in frames:
        a=np.frombuffer(frame,dtype=np.uint8).reshape(1080,1920,3)
        checks.append(min(a[163:835,x:x+912:6,1].std() for x in (40,968)))
    assert len(checks)==len(ids) and min(checks)>15
    print(path.name,len(ids))
if __name__=='__main__':render()

