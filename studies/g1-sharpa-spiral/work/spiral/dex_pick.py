"""Finish the left preshape before reaching the axial edge of the standing roll."""
from dex_sim import *
def pickup():
    for src,tag in [('cup5_ref','pick5_ref'),('retreat_ref','pick7_ref')]:
        fitted=np.load(work/(src+'.npz'))
        t=fitted['t'];dq=fitted['dq']
        # The first collar crossing happens at 1.1 s. Restore the tested
        # tripod through that crossing and release it only after takeoff.
        w=smooth5((t-.18)/.655)*smooth5((2.91-t)/.76)
        dq[:,36:]*=1.-w[:,None]
        np.savez(work/(tag+'.npz'),t=t,dq=dq)
if __name__=='__main__':pickup()
