"""Share flexion between the little-finger base and MCP during the thumb sweep."""
from dex_sim import *
def run():
    default=out/'fullbody'/'main.npz'
    q=np.load(default)['q'][::20,24]
    f=np.load(work/'smooth.npz')
    t=f['t']
    adjust=np.logaddexp(0.,80.*(q+f['dq'][:,24]-.161))/80.
    adjust*=smooth5((t-25.2)/.63)*smooth5((29.7-t)/.68)
    for src,dest in [('smooth','cup5'),('withdraw','cup7')]:
        dq=np.load(work/(src+'.npz'))['dq']
        dq[:,24]-=adjust
        dq[:,25]+=adjust*.87
        np.savez(work/(dest+'_ref.npz'),dq=dq,t=t)
def retreat():
    # A smaller, later extension keeps the released pad off the rim.
    f=np.load(work/'cup5_ref.npz')
    t,dq=f['t'],f['dq']
    pulse=smooth5((t-6.508)/.072)*smooth5((6.76-t)/.128)
    dq[:,45]-=.0064*pulse
    dq[:,47]-=.0013*pulse
    np.savez(work/'retreat_ref.npz',t=t,dq=dq)
if __name__=='__main__':
    run()
    retreat()
