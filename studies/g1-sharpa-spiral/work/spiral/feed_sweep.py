"""Avoid late pad recontact during the second left-hand withdrawal.

At 10.596 s the recorded pad normal Jacobian of the left middle finger
in lip0 is approximately (-77, 13, -44, -18) mm/rad. Prefer distal
extension to shifting the entire wrist toward the fixture. The governor
and contact model stay active. The simulation always starts from rest.
"""
import numpy as np
from feed_pose import DEST,window

def make():
    t=np.arange(801)/25
    for i,scale in enumerate((.70,1.,1.35)):
        dq=np.zeros((len(t),58))
        dq[:,[45,47,48]]=window(t,10.455,10.566,10.635,10.795)[:,None]*scale*np.array([-.004,-.011,-.007])
        np.savez_compressed(DEST/('sweep%d_ref.npz'%i),t=t,dq=dq)

if __name__=='__main__':make()
