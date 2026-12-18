"""Redundant left wrist rotation follows the peel line without changing the pinch radius."""
from dex_fit import *
from dex_turn import solve_turn
def refine(name='final',degrees=15.45,begin=12.95,full=13.57,end=21.92):
    z=dict(np.load(work/'main.npz'))
    dq=np.load(D/'second.npz')['dq'].copy()
    # The two distal links cross between knots during transfer 3.
    dq[:,49:]*=1.-gate(9.34,9.66,9.84,10.15)[:,None]
    dq[:,54]+=.036*np.exp(-((t-9.744)/.099)**2)
    # Cup the hypothenar slightly, abduct to maintain scissor clearance.
    w=np.exp(-((t-17.57)/.187)**2)
    dq[:,24]+=.094*w
    dq[:,26]+=.072*w
    # Unload the axial twist before setting down the roll.
    curve=gate(begin,full,20.71,end)
    for i in np.flatnonzero(curve>0):
        j=st[i]
        d.qpos[:]=z['body_q'][j]
        d.qpos[qidx]+=dq[i]
        dq[i,29:36]+=solve_turn(m,d,z['x'][j],z['axis'][j],degrees*curve[i])
    np.savez(D/(name+'.npz'),t=t,dq=dq,q=z['q'][st]+dq)
if __name__=='__main__':
    refine()
