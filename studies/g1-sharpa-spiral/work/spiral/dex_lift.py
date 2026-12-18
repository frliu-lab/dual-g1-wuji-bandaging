"""Separate the released middle fingertip from the rim during axial withdrawal."""
from dex_sim import *
def run():
    z=np.load(work/'smooth.npz')
    t,q=z['t'],z['dq']
    pulse=smooth5((t-6.475)/.093)*smooth5((6.84-t)/.185)
    # The receiving right tripod is already carrying the roll here.
    q[:,45]-=.022*pulse
    q[:,47]-=.005*pulse
    np.savez(work/'withdraw.npz',t=t,dq=q)
if __name__=='__main__':run()
