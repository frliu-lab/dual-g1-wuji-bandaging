"""Show the low-friction sensitivity experiment with the identical motor references."""
from servo_movie import *
from servo_check import clock
checks=json.loads((work/'stress.json').read_text())
def samples(key):
    path=work/(key+'.npz')
    assert hashlib.sha256(path.read_bytes()).hexdigest()==checks[key]['sha256']
    trial=dict(np.load(path))
    stamp=clock(trial)+pre
    take=(stamp>=17.1)&(stamp<=23.8700001)
    h=trial['trace'][take]
    return trial,stamp[take],h[:,50:53].max(1),h[:,19:22].sum(1).cumsum()*1000*float(trial['dt'])
def render():
    a,t,on,sa=samples('lowGrip')
    b,t2,off,sb=samples('lowOpen')
    assert checks['pass'] and np.array_equal(t,t2)
    # Match the hand reference across the entire grasp.
    window=(a['t']>=11.50)&(a['t']<=18.27)
    assert np.array_equal(a['finger_trace'][window,0,:22],b['finger_trace'][window,0,:22])
    assert sa[-1]==0 and sb[-1]>0 and np.argmax(checks['lowOpen']['loaded_saturation_ms'])==1
    path=work/'Grip_feedback.mp4'
    writer=ff.write_frames(str(path),(1920,1080),fps=25,codec='libx264',macro_block_size=1,output_params=['-crf','18','-preset','fast','-pix_fmt','yuv420p','-movflags','+faststart','-threads','4'],ffmpeg_log_level='error')
    writer.send(None)
    panel=Image.new('RGB',(1920,1080),bg)
    dr=ImageDraw.Draw(panel)
    dr.rectangle((40,36,47,86),fill=teal)
    label(dr,66,56,'剪柄摩擦降低后，触觉反馈有什么用？',43,white,True)
    label(dr,40,132,'右手三指握剪',30,teal,True)
    label(dr,952,132,'下方视角   /   隐藏桌面   /   反馈开启',24,muted,False,'rm')
    label(dr,1010,132,'三指中最高的摩擦利用率',30,white,True)
    label(dr,1880,132,'摩擦系数  0.55',25,muted,False,'rm')
    panel_x=lambda v:1094+round((v-17.1)*761/6.77)
    panel_y=lambda v:576-round(330*v)
    for value in (0,.25,.5,.75,1.):
        y=panel_y(value)
        label(dr,1076,y,f'{value:.0%}',22,muted,False,'rm')
        dr.line((1094,y,1855,y),fill='#b7615e' if value==1 else '#33465b',width=2)
    label(dr,1855,215,'达到 100% 时开始饱和',22,'#ffb6a9',False,'rm')
    for value in range(18,24):
        x=panel_x(value)
        label(dr,x,613,str(value)+' s',21,muted,False,'mm')
    for curve,col in [(off,gold),(on,teal)]:
        # Plot per-pixel maxima. Keep all high-rate data for the numeric readout.
        xy=np.array([panel_x(v) for v in t])
        points=[(int(x),panel_y(curve[xy==x].max())) for x in np.unique(xy)]
        dr.line(points,fill=col,width=4)
    for x,name,col,curve in [(1010,'开启剪柄反馈',teal,on),(1455,'关闭剪柄反馈',gold,off)]:
        label(dr,x,692,name,29,col,True)
        label(dr,x,758,'持剪峰值',22,muted)
        label(dr,x+147,758,f'{curve.max():.1%}',34,white,True)
        label(dr,x,813,'累计饱和',22,muted)
    label(dr,40,902,'模拟指腹法向力',25,muted)
    label(dr,1010,902,'相同的手指目标轨迹，保留关节力矩控制。',25,white)
    label(dr,1010,950,'仅关闭剪柄触觉反馈时，食指出现了短时饱和。',25,white)
    label(dr,40,1030,'利用率为摩擦限幅前的切向力需求除以摩擦上限。图中显示拿起、裁切和放回阶段，未计入桌面松指。',23,muted)
    label(dr,1880,1030,'仿真数据  /  未经实机验证',22,muted,False,'rm')
    with mj.Renderer(m,height=672,width=912,max_geom=3000) as r:
        for k in range(339):
            j=8550+10*k
            stamp=j*.002
            idx=min(len(t)-1,np.searchsorted(t,stamp))
            img=panel.copy()
            dr=ImageDraw.Draw(img)
            C=a['tool'][j,:3]+a['tool'][j,3:12].reshape(3,3)@np.array([.048,-.072,0.])
            img.paste(view(r,a,j,camera(181,40,.27,C)),(40,163))
            label(dr,1880,58,f'仿真时刻   {stamp:.2f} s     /     0.5 倍速',28,teal,False,'rm')
            x=panel_x(stamp)
            dr.line((x,230,x,576),fill=white,width=2)
            for curve,col in [(off,gold),(on,teal)]:
                y=panel_y(curve[idx])
                dr.ellipse((x-7,y-7,x+7,y+7),fill=col)
            for xx,ss,col in [(1157,sa,teal),(1602,sb,gold)]:
                label(dr,xx,813,f'{ss[idx]:.2f} ms',33,col,True)
            for n,f in enumerate(a['contact_log'][j,:3]):
                xx=40+298*n
                label(dr,xx,954,['拇指','食指','中指'][n],24,muted)
                label(dr,xx+74,954,f'{f:.2f} N',30,white,True)
            if k in [82,170,262]:img.resize((1152,648)).save(work/f'feedback{k}.jpg',quality=96)
            writer.send(img.tobytes())
    writer.close()
    stream=ff.read_frames(str(path))
    meta=next(stream)
    assert meta['size']==(1920,1080) and meta['fps']==25
    n=0
    for frame in stream:
        v=np.frombuffer(frame,dtype=np.uint8).reshape(1080,1920,3)
        assert v[163:835:5,40:952:5,1].std()>15
        n+=1
    assert n==339
    print(path.name,n,path.stat().st_size)
if __name__=='__main__':render()

