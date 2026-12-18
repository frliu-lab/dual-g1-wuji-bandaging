from fit_shears import *
reset(.6,-1,x=.37)
def stroke():
    # Solve transport in both directions around the open configuration.
    seed=np.load(work/'seed.npz')['q']
    s=rev(seed)
    track=list(s)
    q=s[-1].copy()
    for i in range(103,217):
        f=(i-24)/25
        ip=min(102,max(0,int(round(24+(6.71-f)*25))))
        fit(q,f,s[ip],12)
        track.append(q.copy())
    track=np.array(track)
    evaluate(track)
    return track
def passage(q1,q2,t1,t2,via=[]):
    frames=np.arange(t1,t2+1)
    route=[q1]+via+[q2]
    return linepath(frames,np.linspace(t1,t2,len(route)),route)
def issue(qs,X=reels[-1]+shift,A=axis):
    bad=[]
    for i,q in enumerate(qs):
        physical(q,X,A)
        for c in d.contact:
            if check(c) and c.dist<-.00001:bad.append((-c.dist*1e3,i,*[label(g) for g in c.geom]))
    print('bad',len(bad),max(bad,default=0),'speed',abs(np.diff(qs,axis=0)).max()*25)
def prepare():
    s=stroke()
    print('first/last',s[[0,-1],:7])
    pick=np.load(work/'left.npz')['bridge'][-1]
    s[:,29:]=pick[29:]
    for via in [[],[ref[0]],[ref[22]]]:
        u=passage(pick,s[0],0,50,via);u[:,29:]=pick[29:]
        issue(u)
    np.savez(work/'handle.npz',q=s)
if __name__=='__main__':prepare()

