"""Compare validated simulations using 100 Hz physical samples, equal clocks and cameras."""
import os,sys
os.environ['NIP_VIEW_SUBDIVISIONS']='4'
from wbc_view import *
from nip_release import load_pair

def angle(z,q):return np.degrees(z['q'][:,q])
def speed(z,q):
    # Central secant across one presentation frame, at the actual sample time.
    x=z['q'][:,q]
    return np.abs(np.roll(x,-10)-np.roll(x,10))/.040

def pane(i,t,j,images,stage,curves,metric,unit,headline,times,maxi,sub):
    img=Image.new("RGB",(1920,1080),bg)
    dr=ImageDraw.Draw(img)
    a,b=times
    dr.rectangle([40,38,46,83],fill=teal)
    label(dr,66,57,"双手动作对比",42,white,True)
    label(dr,374,60,"G1   ×   Sharpa Wave",27,muted)
    label(dr,1880,54,f"仿真时间  {t:05.2f} s     /     0.25 倍速",27,white,False,'rm')
    label(dr,40,124,'调整前',30,gold,True)
    label(dr,968,124,'调整后',30,teal,True)
    label(dr,920,124,headline,24,white,False,'rm')
    label(dr,1880,124,headline,24,white,False,'rm')
    for k,(view_img,color) in enumerate(zip(images,(gold,teal))):
        x=40+928*k
        img.paste(view_img,(x,161))
        label(dr,x,851,metric,23,muted)
        label(dr,x+912,851,f'{curves[k][j]:.1f} {unit}',28,color,True,'rm')
        dr.rounded_rectangle((x,880,x+912,986),5,fill='#162a3a')
        def px(v):return x+11+round((v-a)/(b-a)*890)
        def py(r):return 972-round(78*r/maxi)
        dr.line([(x+10,933),(x+902,933)],fill='#2c4355',width=1)
        pts=[(px(u/500.),py(curves[k][u])) for u in range(int(a*500),int(b*500),5)]
        dr.line(pts,fill=color,width=4,joint='curve')
        xp,yp=px(t),py(curves[k][j])
        dr.line((xp,884,xp,982),fill='#ccdbe2',width=2)
        dr.ellipse([xp-6,yp-6,xp+6,yp+6],fill=white)
    label(dr,40,1026,f'{i+1:02d}    {stage}     ·     {sub}',25,white,True)
    label(dr,1880,1026,'同一机位   /   100 Hz 仿真回放',22,muted,False,'rm')
    return img

def run(key):
    folder,_,trial=load_pair(key)
    _,_,base=load_pair('mesh4v1')
    sims=[base,trial]
    assert all(int(z['refine'])==4 for z in sims)
    cuts=[]
    if np.max(abs(trial['q'][3000:5600,43]-base['q'][3000:5600,43]))>.005:
        cuts.append((10.10,10.97,43,speed,'左食指近端指间关节角速度','rad/s','交接后松开卷轴','左手退让','按相同的 40 ms 时间窗计算角速度',226,-24,.396,[.30,.01,1.101]))
    cuts.extend([
      (25.72,26.95,25,angle,'右小指掌指关节屈曲角','°','压带前的手形','预备按压','观察小指向掌心收拢的幅度',302,48,.374,[.280,-.034,.92]),
      (28.02,29.71,9,angle,'右拇指掌指关节屈曲角','°','离开带尾后放松','按压后撤手','观察拇指松开后如何回到自然手形',177,72,.428,[.233,.012,.944])])
    name='Sharpa_hand_comparison'
    target=folder/(name+'.mp4')
    writer=ff.write_frames(str(target),(1920,1080),fps=25,codec='libx264',macro_block_size=1,
        output_params=['-crf','16','-preset','fast','-movflags','+faststart','-threads','4'],ffmpeg_log_level='error')
    writer.send(None)
    frame=0
    with mj.Renderer(m,height=650,width=912,max_geom=3000) as r:
        for i,(a,b,idx,fun,metric,unit,headline,stage,sub,az,el,dist,pos) in enumerate(cuts):
            curves=[fun(z,idx) for z in sims]
            maxi=max(np.max(y[round(a*500):round(b*500)]) for y in curves)*1.03
            for k in range(round(a*100),round(b*100)):
                j=k*5
                cam=camera(az,el,dist,pos)
                images=[view(r,z,j,cam) for z in sims]
                img=pane(i,k/100,j,images,stage,curves,metric,unit,headline,(a,b),maxi,sub)
                if k in (1048,1059,2540,2608,2640,2825,2885,2925,2970):
                    img.resize((960,540)).save(folder/(name+str(k)+'.jpg'),quality=93)
                writer.send(img.tobytes());frame+=1
    writer.close()
    print(target.name,frame,'frames',flush=True)
    from nip_media import video
    evidence=video(target,frame)
    evidence['comparisons']=[dict(start_s=a,end_s=b,joint=idx) for a,b,idx,*_ in cuts]
    (folder/'comparison_checks.json').write_text(json.dumps(evidence,indent=2))
if __name__=='__main__':run(sys.argv[1])

