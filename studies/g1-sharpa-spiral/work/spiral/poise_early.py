"""Additional early release candidate, measured against braid3."""
from poise_fit import *
if __name__=='__main__':
    prepare()
    z=load('braid3')
    dq=np.zeros((801,58))
    for start in (6.,10.):
        dq+=refit(z,True,start+.24,start+.88,start+.41,strength=2.4,index=True,steps=7)
    evaluate(z,dq)
    np.savez_compressed(root/'poise_2.npz',t=T,dq=dq)

