from apparatus import OUT, scene, references, np, mj
from muscle import Grip,smooth
from sense import Touch
import time

def run(dt=.0005,closed=True,stop=5.4,step=.004,offset_mm=0.,load_N=12.,verbose=False):
    if not all(np.isclose(k/dt, round(k/dt)) for k in (stop,step)) or step<dt:
        raise ValueError("nonintegral clock")
    x=np.load(OUT/'reference.npz')
    m,d,ids,obj,sup=scene(dt,x['ref'],x['ctr'],x['B'],offset_mm=offset_mm)
    ctl=Grip(m,ids,x['ctr'],x['B'],x['ref'],closed)
    forbidden=set()
    sensed=Touch(m,obj,dt)
    log=[]
    fb=np.zeros((2,6))
    start=time.perf_counter()
    for j in range(round(stop/dt)):
        t=j*dt
        if j%round(step/dt)==0:
            mj.mj_forward(m,d)
            ctl.apply(m,d,t,fb,step)
        q,v,act=d.qpos.copy(),d.qvel.copy(),d.act.copy()
        d.qfrc_applied[sup]=d.qfrc_bias[sup]
        f=load_N*smooth((t-2.)/.28)*smooth((3.40-t)/.28)
        d.qfrc_applied[-2:]=[f,-f]
        mj.mj_step(m,d)
        fb=sensed.update(d)
        for c in d.contact:
            pair=set(map(int,c.geom))
            if not any(obj[h] in pair and any(g in pair for g,ch in sensed.channel_by_geom.items()
                                              if ch[0]==h) for h in (0,1)):
                forbidden.add(tuple(c.geom))
        if forbidden:raise ValueError(f'unexpected contacts: {forbidden}')
        if j%round(.2/dt)==0 and verbose:print(round(t,3),fb[0].round(2),ctl.last[0].round(2),round(max(d.ctrl),2),(d.qpos[-2:]*1000).round(2),flush=True)
        log.append([q,fb.copy(),sensed.raw.copy(),ctl.des.copy(),ctl.last.copy(),d.ctrl.copy(),
                    min([0.]+[c.dist for c in d.contact]),v,act,sensed.shear.copy(),sensed.levels.copy(),f])
        if d.warning.number.any() or abs(d.time-t-dt)>1.e-8:raise ValueError('integration')
    res=dict(zip(('q','fb','raw','target','press','ctrl','min_gap','v','act','shear','levels','load'),map(np.array,zip(*log))))
    print('runtime',round(time.perf_counter()-start,2),'max vel',np.max(abs(res['v'])),'peak force',np.max(res['raw']),'gap',res['min_gap'].min(),flush=True)
    return res

if __name__=='__main__':
    np.set_printoptions(precision=3,suppress=True)
    ref,ctr,B=references()
    np.savez(OUT/'reference.npz',ref=ref,ctr=ctr,B=B)
    run(verbose=True)
