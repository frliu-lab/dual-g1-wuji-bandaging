"""Quarter speed comparison of edge loading after release."""
from cloth_movie import *
def measure(name):
    run=dict(np.load(folder/(name+'.npz')))
    cut=int(run['seam'])
    k=int(stats[name]['last_grip_s']*100)+1
    delta=np.linalg.norm(run['web'][:,:cut+1].astype(float)-run['web'][k,:cut+1],axis=-1).max(axis=(1,2))*1000
    assert np.isclose(delta[k:].max(),stats[name]['maximum_node_motion_after_release_mm'])
    return run,delta
def draw(k,r,tests):
    img=Image.new('RGB',(1920,1080),bg)
    dr=ImageDraw.Draw(img)
    dr.rectangle([40,35,47,83],fill=teal)
    label(dr,69,56,'松手后的带尾拉力测试',42,white,True)
    label(dr,1880,58,f'{k/100:.2f} s     /     0.25 倍速     /     仿真',28,muted,False,'rm')
    for i,(run,y) in enumerate(tests):
        x=40+928*i
        col=[gold,teal][i]
        label(dr,x,127,['均匀自粘布带','末端加强的自粘布带'][i],31,col,True)
        label(dr,x+912,127,f'当前最大位移    {y[k]:.2f} mm',27,white,True,'rm')
        img.paste(view(r,run,k*5,cams[5]),(x,163))
        dr.rectangle([x,858,x+912,990],fill='#1f3247')
        dr.rectangle([x+196,858,x+294,990],fill='#4e4e46')
        line=[(x+round((s-908)*912/149),984-round(y[s]*5)) for s in range(908,k+1)]
        dr.line(line,fill=col,width=4)
        a,b=line[-1]
        dr.ellipse((a-6,b-6,a+6,b+6),fill=col)
        label(dr,x+895,884,f'全程峰值   {y[908:1058].max():.2f} mm',25,col,True,'rm')
    label(dr,40,1034,'同一时间施加 0.10 N 径向外拉力，持续 160 ms。曲线表示布料节点相对松手后首帧的最大位移。',23,muted)
    label(dr,1880,1034,'正在外拉' if 940<=k<956 else ('加载前' if k<940 else '已卸载'),26,gold if 940<=k<956 else teal,True,'rm')
    return img
if __name__=='__main__':
    assert stats['probe_pass']
    tests=[measure(n) for n in ('plain','checkB')]
    target=folder/'Sharpa_edge_load.mp4'
    writer=ff.write_frames(str(target),(1920,1080),fps=25,codec='libx264',macro_block_size=1,output_params=['-crf','17','-preset','fast','-movflags','+faststart','-threads','3'],ffmpeg_log_level='error')
    writer.send(None)
    with mj.Renderer(m,height=672,width=912,max_geom=3000) as r:
        for k in range(908,1058):
            img=draw(k,r,tests)
            if k==int(tests[0][1][908:1058].argmax()+908):img.resize((1152,648)).save(folder/'pull.jpg',quality=94)
            writer.send(img.tobytes())
    writer.close()
    reader=ff.read_frames(str(target))
    assert next(reader)['size']==(1920,1080)
    for i,frame in enumerate(reader):
        raw=np.frombuffer(frame,dtype='u1').reshape(1080,1920,3)
        assert min(raw[163:835,x:x+912:4].std() for x in (40,968))>20
    assert i==149
    print(target.name,target.stat().st_size)

