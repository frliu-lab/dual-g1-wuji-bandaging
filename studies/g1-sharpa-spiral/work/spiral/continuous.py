from ribbon import *
from audit import audit
if __name__=='__main__':
    data=dict(np.load(out/'polish.npz'))
    qs=data['q']
    init=qs.copy()
    for it in range(16):
        qs=improve(qs,init,10,pinch=.95,dense=True)
        np.savez(out/'continuous.npz',**dict(data,q=qs))
        if it in (3,8,12,15):audit('continuous')

