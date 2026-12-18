"""Constrain MCP spread while retracting the ulnar side from the loose edge."""
from dex_fit import *
def arc():
    z,Q,goal=prep()
    fit(z,Q,goal,0,np.arange(595,765),18,detail=True,arc=True)
    f=np.load(D/'pivot7.npz')
    dq=f['dq'].copy()
    u=gate(24.87,25.23,29.4,30.16)[:,None]
    dq[:,:29]+=u*(Q[:,:29]-z['q'][st,:29]-dq[:,:29])
    dq[:,26]+=.042*np.exp(-((t-26.58)/.117)**2)
    np.savez(D/'smooth.npz',t=t,dq=dq)
if __name__=='__main__':arc()
