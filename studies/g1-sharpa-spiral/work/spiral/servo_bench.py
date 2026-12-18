"""Isolated three-pad test with the same joint dynamics, previous torso fixed."""
from servo_sim import *
from tool_audit import clearance
def bench(name='test',dt=.0005,path='seat_best',mass=.038,mu=.78,load=.1,end=18.94,delay=.18,save=True,**params):
    t=10.6+dt*np.arange(round((end-10.6)/dt))
    nom=np.tile(np.load(old/'left.npz')['bridge'][-1],(len(t),1))
    nom[:,:29]=trajectory(t,path,delay)
    nom[:,24]-=.036*np.exp(-((t-10.94)/.135)**2)
    nom[:,25]-=.129*(np.exp(-((t-11.56)/.54)**4)+np.exp(-((t-18.27)/.54)**4))
    drive=Drive(dt,nom,**params)
    hist=[];qs=[]
    for j,q in enumerate(nom):
        qact=drive.pose(np.clip(q,lo,hi))
        P=d.xpos[bodies.ravel()]+np.einsum('ijk,ik->ij',d.xmat[bodies.ravel()].reshape(-1,3,3),m.geom_pos[padids.ravel()])
        R=d.xmat[bodies[0]].reshape(3,3,3)
        if j==0:
            cutter=Cutter(dt,tp.C0,tp.B0,P[:3],mass,mu)
            prevR=R
        rot=R@prevR.transpose(0,2,1)
        prevR=R
        spin=np.ascontiguousarray((rot[:,[2,0,1],[1,2,0]]-rot[:,[1,2,0],[2,0,1]])*(.5/dt))
        data=cutter.advance(P[:3],spin,.45 if 14.879<=t[j]<15.014 else 0.,[0.,0.,-load if 13.62<=t[j]<13.78 else 0.])
        drive.update(j,P,data,save=save and j%4==0)
        hist.append(data.copy());qs.append(qact)
    h=np.array(hist)
    if save:np.savez(work/(name+'.npz'),t=t,trace=h,q=np.array(qs),**drive.export())
    i=(t>11.55)&(t<18.28)
    peak=h[i,50:53].max(1)
    print(name,'normal',h[i,13:16].min(0),h[i,13:16].max(0),'fric',peak.max(),t[i][peak.argmax()],'slip',h[i,19:22].sum()*dt,'offset',np.hypot(h[i,24:27],h[i,27:30]).max()*1000,'gap',clearance(h).min(),'other',h[:,19:22].sum()*dt)
    fail=np.nonzero((h[:,19:22]>0))
    print('sliding',np.max(h[fail[0],13+fail[1]],initial=0),np.max(h[:,53:56]),t[fail[0]][:1],t[fail[0]][-1:])
    return t,h
if __name__=='__main__':bench()

