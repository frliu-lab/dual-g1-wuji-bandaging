"""Contact-aware smooth corrections applied only to the hand servo targets."""
from feed_pose import DEST,window
import numpy as np

def design():
    with np.load(DEST/'cover2_ref.npz') as ref:
        t=ref['t']
        base=ref['dq']
    thumb=np.zeros_like(base)
    for shift in (0.,4.):
        w=window(t-shift,6.19,6.37,6.43,6.64)
        thumb[:,36:39]+=w[:,None]*np.array([.0011,-.0046,.0042])
    np.savez_compressed(DEST/'liftthumb.npz',t=t,dq=thumb)
    for i,(curl,bias,thumb) in enumerate(((1.,0.,0.),(1.35,.0025,0.),(1.15,0.,.002))):
        a=base.copy()
        # Move the ulnar fingers on approach before the web gets close.
        a[:,[54,56]]+=curl*window(t,7.34,7.68,8.34,8.85)[:,None]*np.array([.022,.023])
        if bias:
            a[:,47]+=bias*window(t,6.16,6.31,6.39,6.51)
        if thumb:
            a[:,8]+=thumb*window(t,11.81,12.04,12.21,12.47)
        np.savez_compressed(DEST/('ease%d_ref.npz'%i),t=t,dq=a)

if __name__=='__main__':design()
