from studio import *
import sys
@lru_cache(None)
def font(size,bold=False):
    return ImageFont.truetype('C:/Windows/Fonts/msyh'+('bd' if bold else '')+'.ttc',size)
bg='#0d1928'
white='#f1f7fa'
teal='#66dbcb'
muted='#abc1d3'
gold='#ffcd84'
def label(draw,x,y,txt,sz=27,col=white,bold=False,anchor='lm'):
    draw.text((x,y),txt,font=font(sz,bold),fill=col,anchor=anchor)
def canvas(k,a,b,detail=False):
    img=Image.new('RGB',(1920,1080),bg)
    draw=ImageDraw.Draw(img)
    draw.rectangle([40,43,47,92],fill=teal)
    label(draw,72,64,'前臂螺旋包扎',45,white,True)
    label(draw,385,68,'单台 G1  ×  双 Sharpa Wave',30,muted)
    label(draw,1880,67,f'{k/25:05.2f}  /  08.00 s    ·    {k+1:03d} / 200 帧',28,white,False,'rm')
    label(draw,40,148,'真人示范' if not detail else '正面近景',32,white,True)
    label(draw,952,148,'有来医生   ·   原片 01:15–01:23' if not detail else '手指与卷轴',24,muted,False,'rm')
    label(draw,968,148,'机器人重定向' if not detail else '侧面视角',32,teal,True)
    label(draw,1880,148,'运动学回放   /   25 fps',24,muted,False,'rm')
    img.paste(a,(40,188))
    img.paste(b,(968,188))
    x=lambda j:40+int(j/199*1840)
    draw.rounded_rectangle([40,899,1880,906],3,fill='#304459')
    draw.rounded_rectangle([40,899,max(48,x(k)),906],3,fill=teal)
    events=[(0,'左手从下方送卷'),(15,'上方交接'),(21,'右手向前绕带'),(64,'下方交接'),(70,'左手从后方回送'),(113,'上方交接'),(122,'右手向前绕带'),(157,'下方交接'),(163,'左手从后方回送')]
    for j in (15,64,113,157):
        draw.ellipse([x(j)-7,895,x(j)+7,909],fill=gold)
    draw.ellipse([x(k)-11,891,x(k)+11,913],fill=white)
    current=max(i for i,(j,_) in enumerate(events) if k>=j)
    label(draw,40,968,'机器人动作',25,muted)
    label(draw,202,966,events[current][1],35,white,True)
    label(draw,1880,966,'双臂 14 关节    +    双手 44 关节',27,teal,False,'rm')
    label(draw,40,1031,'左右以操作者自身为准。卷轴路径和遮挡部分由视频估计，绷带按几何轨迹绘制。',23,muted)
    label(draw,1880,1031,'未验证抓力与绷带张力',23,muted,False,'rm')
    return img
def run(test=False,detail=False):
    name='G1_Sharpa_detail' if detail else 'Human_G1_Sharpa_sync'
    if not detail:
        video=ff.read_frames(str(out/'forearm_spiral_75s_83s.mp4'),pix_fmt='rgb24')
        meta=next(video)
        assert meta['fps']==25 and meta['size']==(1280,720)
    if not test:
        writer=ff.write_frames(str(out/(name+'.mp4')),(1920,1080),fps=25,codec='libx264',macro_block_size=1,output_params=['-crf','16','-preset','fast','-movflags','+faststart','-threads','5'],ffmpeg_log_level='error')
        writer.send(None)
    with mj.Renderer(m,height=672,width=912,max_geom=3000) as r:
        for k in range(200):
            if not detail:
                src=Image.frombytes('RGB',(1280,720),next(video))
                a=src.crop((302,0,1279,720)).resize((912,672),Image.Resampling.LANCZOS)
            if test and k not in (16,58,112,159):continue
            if detail:a=frame(r,k,cams[2])
            b=frame(r,k,cams[1 if detail else 0])
            img=canvas(k,a,b,detail)
            if k in (16,58,112,159):img.resize((1152,648)).save(out/(name+str(k)+'.jpg'),quality=94)
            if not test:writer.send(img.tobytes())
    if not test:writer.close()
    if not detail:video.close()
if __name__=='__main__':run('--test' in sys.argv,'--detail' in sys.argv)

