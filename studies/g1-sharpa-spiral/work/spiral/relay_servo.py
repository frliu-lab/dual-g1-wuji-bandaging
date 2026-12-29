"""Receiving-pad motion under donor load. Distances are in mm."""
from math import asin, degrees, isfinite
KEYS=('relief','yielding','middle','opposition','damp')
LIMIT=(.16,.15,.15,.07,.45,.23,.14)


def smooth(x):
    x=max(0.,min(1.,x))
    return x*x*(3.-2.*x)


def parse(values):
    values=tuple(map(float,values.split(',')))
    if len(values)==12:values=values[:7]+(0.,0.)+values[7:]+(0.,0.)
    if len(values)!=16 or not all(map(isfinite,values)):raise ValueError('receiving coefficients')
    low,high=values[:2]
    if not .4<=low<high<=1.2 or high-low<.010:raise ValueError('preview interval')
    a,b=values[2:9],values[9:16]
    for x,y,m in zip(a,b,LIMIT):
        if max(abs(x),abs(y))>m:raise ValueError('receiving target bounds')
    return low,high,a,b


def level_fraction(axis_y):
    """One-sided trim from sensed tilt on approach to the table.

    The nominal tilt is local to this transfer path. Rotate the finger targets
    toward upright and compensate the lateral arc about the tripod centre.
    The existing 740 ms seat ramp blends both adjustments into the descent.
    """
    if not -1.<=axis_y<=1.:raise ValueError('invalid reel direction')
    return smooth(degrees(asin(axis_y)-asin(.52775))/.24)


def receive(loop,config,t,gap,donor,sense):
    if abs(t-6.284)<.0001:
        lo,hi,first,last=config
        blend=smooth((gap-lo)/(hi-lo))
        loop.pad_curve=tuple(x+blend*(y-x) for x,y in zip(first,last))
    relief,yielding,middle,opposition,damp,travel,buffer=loop.pad_curve
    active=.001*smooth(donor/.08)
    # First shape the approach, then progressively back off on the filtered
    # index force. The donor and nominal torque feedback stay active.
    start=smooth((t-6.284)/.008)*smooth((6.323-t)/.022)
    hold=smooth((t-6.291)/.011)*smooth((6.345-t)/.027)
    load=min(.25,max(0.,sense-.035))
    loop.index_open+=active*(relief*start+yielding*hold+damp*load*hold)
    loop.mid_touch+=active*middle*smooth((t-6.294)/.022)*smooth((6.369-t)/.044)
    # Assist seating along the reel axis and decay the extra pressure
    # smoothly as the receiving tripod starts carrying the load.
    if travel:loop.left_axis+=active*travel*smooth((t-6.318)/.024)*smooth((6.390-t)/.034)
    if buffer:loop.mid_touch+=active*buffer*smooth((t-6.365)/.030)*smooth((6.455-t)/.050)
    loop.soft_touch+=active*opposition*smooth((t-6.340)/.040)*smooth((6.454-t)/.068)
