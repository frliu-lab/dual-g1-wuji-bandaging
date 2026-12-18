from ribbon import *
if __name__=='__main__':
    data=dict(np.load(out/'ribbon.npz'))
    qs=data['q']
    init=qs.copy()
    for it in range(19):
        qs=improve(qs,init,10,pinch=min(1.35,.25+it*.15))
        report(qs)
        np.savez(out/'polish.npz',**dict(data,q=qs))

