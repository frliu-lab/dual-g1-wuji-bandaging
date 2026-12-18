from dynamic_sim import *
from manual_audit import scan,settools
def clearance(v):
    T=v[:,3:12].reshape(-1,3,3);p=v[:,:3]-center
    p-=np.outer(p@axis,axis)
    vals=[]
    for k in (0,1):
        a=v[:,12:13]*k
        y=T[:,:,1]*np.cos(a)+T[:,:,0]*np.sin(a)
        y-=np.outer(y@axis,axis)
        h=np.clip(-np.sum(p*y,axis=1)/(np.sum(y*y,axis=1)+1e-15),0,.17)
        vals.append(np.linalg.norm(p+y*h[:,None],axis=1)-.048)
    return np.minimum(*vals)*1000
def report(z):
    v=z['trace'];t=10.5+(np.arange(len(v))+1)*float(z['dt'])
    free=(v[:,22]<.01)&(t>11.56)&(t<18.27)
    i=np.flatnonzero(free)
    print('clear',clearance(v).min(),'flight',t[i[0]],t[i[-1]],len(i),i[-1]-i[0]+1)
    print('grip',v[i,13:16].min(0),v[i,13:16].max(0),'slip',v[i,19:22].sum(0)*z['dt'],'offset',np.linalg.norm(v[i,24:27]+1j*v[i,27:30],axis=1).max()*1000)
    print('contacts',scan(z,5))
if __name__=='__main__':
    z=dict(np.load(work/(sys.argv[1]+'.npz')))
    report(z)

