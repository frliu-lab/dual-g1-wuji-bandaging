"""Adjust the left thumb posture and blend the free-hand approach before control."""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from settle_plan import quintic,reserve

def approach(nom,t,dt,width):
    if not 0 <= width <= 45:
        raise ValueError('pregrasp blend in milliseconds')
    if not width:return
    keep=t<.33
    pose=nom[keep,36:58]
    smooth=gaussian_filter1d(pose,.001*width/dt,axis=0,mode='nearest')
    nom[keep,36:58]+=quintic((.185-t[keep])/.100)[:,None]*(smooth-pose)

def reach(nom,t,dt,width):
    """Soften finger preshaping only while approaching the stationary roll."""
    if not 0 <= width <= 80:
        raise ValueError('reach blend in milliseconds')
    if not width:return
    keep=t<1.70
    pose=nom[keep,36:58]
    smooth=gaussian_filter1d(pose,.001*width/dt,axis=0,mode='nearest')
    # Fully back to the nominal closure before contact and tactile load ramp.
    # Do not round the little-finger clearance manoeuvre at 0.414 s.
    weight=quintic((t[keep]-.53)/.26)*quintic((1.337-t[keep])/.215)
    nom[keep,36:58]+=weight[:,None]*(smooth-pose)

def join_free(nom,t,dt,width):
    """Round reference splices of the unloaded ring and little fingers."""
    if not 0 <= width <= 35:
        raise ValueError('splice blend in milliseconds')
    if not width:return
    for center in (13.6,25.4):
        s=np.abs(t-center)
        keep=s<.26
        if not keep.any():continue
        pose=nom[keep,49:58]
        blend=gaussian_filter1d(pose,.001*width/dt,axis=0,mode='nearest')
        nom[keep,49:58]+=quintic((.16-s[keep])/.09)[:,None]*(blend-pose)

def prepare(nom,t,dt,kinematics,ctrl):
    approach(nom,t,dt,ctrl.pregrasp_ms)
    reach(nom,t,dt,getattr(ctrl,'reach_ms',0.))
    join_free(nom,t,dt,getattr(ctrl,'quiet_ms',0.))
    if not ctrl.palm_bias:return
    # Sample the smooth reference correction only. Keep the original motion,
    # independent tactile loop and full-rate forward dynamics.
    skip=max(1,round(.008/dt))
    idx=np.unique(np.r_[np.arange(0,len(t),skip),len(t)-1])
    clock=t[idx]
    def pulse(a,b,c,d):
        return quintic((clock-a)/(b-a))*quintic((d-clock)/(d-c))
    turn=-(ctrl.palm_bias+ctrl.first_open*pulse(6.40,6.60,6.83,7.28)
           +ctrl.third_open*pulse(10.14,10.39,10.86,11.22))
    points=nom[idx].copy()
    if ctrl.local_thumb:
        windows=(ctrl.palm_bias*(pulse(5.89,6.29,7.73,7.97)+pulse(10.10,10.37,11.99,12.26))
             +ctrl.first_open*pulse(6.44,6.60,6.78,7.03)
             +ctrl.third_open*pulse(10.19,10.41,10.88-ctrl.thumb_return,11.17-ctrl.thumb_return)
             +ctrl.last_bias*(pulse(12.91,13.25,14.04,14.46)+pulse(21.,21.4,24.05,24.24)
                               +pulse(26.45,26.73,27.45,27.74))
             +ctrl.lift_bias*(pulse(2.64,3.,4.14,4.48)+pulse(5.25,5.53,5.71,5.96)))
        windows-=ctrl.thumb_dip*pulse(10.455,10.57,10.641,10.8)
        windows+=ctrl.free_spread*(pulse(6.70,6.96,7.52,7.69)+pulse(10.72,10.98,11.50,11.68))
        windows+=ctrl.spare_first*pulse(5.97,6.29,7.52,7.70)
        windows+=ctrl.spare_free*pulse(10.67,10.88,11.38,11.64)
        windows+=ctrl.spare_last*pulse(11.43,11.67,12.36,12.63)
        reserve(points,clock,kinematics,-windows,arm_weight=ctrl.bias_weight or .17)
    else:
        reserve(points,clock,kinematics,turn,arm_weight=ctrl.bias_weight or .75)
    correction=points[:,29:49]-nom[idx,29:49]
    nom[:,29:49]+=CubicSpline(clock,correction)(t)
