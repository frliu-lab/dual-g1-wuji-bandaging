"""Compose reference corrections on the original 25 Hz control knots."""
from feed_shape import dest
from feed_away import cloth_tuck
from feed_pose import window
import numpy as np

def assemble():
    t=np.arange(801)/25
    def read(key):
        with np.load(dest/(key+'.npz')) as z:
            assert np.allclose(t,z['t'])
            return z['dq']
    y=read('wide2')+read('thumbseat')+read('edge3')
    for key,swivel,curl in (('cover',0.,0.),('cover2',.32,.06),('cover3',.52,.11)):
        # Short lateral adjustment of the trailing fingers as load moves
        # into the other hand. The pinching fingers retain load feedback.
        dq=y+swivel*cloth_tuck()
        if swivel:
            # Extra CMC clearance after the thumb has released.
            dq[:,37]-=.008*(window(t,6.43,6.54,6.70,6.91)+window(t,10.43,10.54,10.70,10.91))
        dq+=curl*window(t,7.22,7.67,8.41,9.31)[:,None]*read('pinky')
        np.savez_compressed(dest/(key+'_ref.npz'),t=t,dq=dq)

if __name__=='__main__':assemble()

