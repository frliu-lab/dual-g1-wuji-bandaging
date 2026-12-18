from trajectory import *
span=m.geom('span').id
m.geom_contype[span]=m.geom_conaffinity[span]=1
m.body_contype[m.geom_bodyid[span]]=m.body_conaffinity[m.geom_bodyid[span]]=1
m.geom_size[arm,0]=.0474
if __name__=='__main__':
    data=dict(np.load(out/'trajectory.npz'))
    qs=data['q']
    init=qs.copy()
    report(qs)
    for it in range(22):
        qs=improve(qs,init,max(it-8,0))
        report(qs)
        np.savez(out/'ribbon.npz',**dict(data,q=qs))

