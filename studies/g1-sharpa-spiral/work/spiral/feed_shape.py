"""Blend independent reference offsets at 25 Hz. No changes to physical states."""
from pathlib import Path
import numpy as np
from feed_pose import window
import sys
dest=Path(__file__).resolve().parents[2]/'outputs/video_retarget/feed'
def compose(key='flare',edge=1.,ring=.012,seated='',free=False,lift=0.,tool=False,reach=0.,index=0.,delay=0.,press=False,clear=False):
    t=np.arange(801)/25.
    dq=np.zeros((len(t),58))
    def add(tag,scale=1.):
        with np.load(dest/(tag+'.npz')) as v:
            assert np.allclose(t,v['t'])
            dq[:]+=scale*v['dq']
    if clear:
        add('wrist')
        add('away')
    if press:
        add('press_clear')
    if edge:
        add('pinky',edge)
    if seated:add(seated)
    if free:add('gesture')
    # Keep the ulnar fingers extended as the roll tilts. The DIP is
    # unloaded, while the thumb, index and middle finger carry the load.
    phase=window(t,11.58,12.36,14.18,15.11)
    dq[:,49]-=ring*phase
    dq[:,51]-=ring*.45*phase
    if reach or index:
        v=window(t,6.41+delay,6.51+delay,6.64,6.90)+window(t,10.41+delay,10.51+delay,10.64,10.90)
        dq[:,45]-=reach*v
        dq[:,41]-=index*v
    if tool:
        steer=window(t,17.28,17.52,17.84,18.08)+window(t,22.96,23.2,23.52,23.76)
        dq[:,20]-=.010*steer
        dq[:,22]-=.0045*steer
    if lift:
        # Lift diagonally off the rolling surface before withdrawing axially.
        w=window(t,6.416,6.52,6.65,6.86)+window(t,10.416,10.52,10.65,10.86)
        dq[:,45]-=lift*w
        dq[:,41]-=.46*lift*w
    np.savez_compressed(dest/(key+'.npz'),t=t,dq=dq)
def controls():
    # Reconstruct the small reference assets from their independent fits.
    from feed_edge import design
    t=np.arange(801)/25
    np.savez_compressed(dest/'pinky.npz',t=t,dq=design())
    t=np.arange(801)*.04
    def on(x):
        x=np.clip(x,0.,1.)
        return x**3*(10-15*x+6*x*x)
    u=on((t-25.96)/.28)*on((26.76-t)/.32)
    v=on((t-25.12)/.52)*on((29.7-t)/.54)
    w=on((t-25.04)/.54)*on((26.96-t)/.54)
    dq=np.zeros((len(t),58))
    dq[:,20]=.19*w
    dq[:,21]=-.018*w
    dq[:,25]=.28*w
    dq[:,26]=-.05*w-.025*v+.045*u
    np.savez_compressed(dest/'press_clear.npz',t=t,dq=dq)
    compose('flare')
    compose('broad',1.,.01,'seat',True)
    compose('newseat',1.,.011,'seat3',True)
    for i,lift in enumerate((.014,.028)):
        compose('flight'+str(i),1.,.012,'seat3',True,lift)
    compose('safe',1.,.012,'seat3',True,.005,True)
    for key,edge in [('rested',1.),('soft',1.3)]:
        compose(key,edge,.012,'seat3',True,0.,True,0.,0.,0.,True)
    for key,edge,clear in [('catch',1.38,False),('wide',1.38,True),('wide2',1.49,True)]:
        compose(key,edge,.012,'seat3',True,0.,True,.036,.025,0.,True,clear)
if __name__=='__main__':
    if '--rebuild' in sys.argv:controls()
    else:compose(*sys.argv[1:])

