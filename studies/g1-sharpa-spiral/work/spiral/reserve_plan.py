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

def relax_free(nom,t,dt,width):
    """Round the free thumb, index and middle reference after putting down the roll."""
    if not 0. <= width <= 45.:
        raise ValueError('free-hand blend in milliseconds')
    if not width:
        return
    distance = np.abs(t-25.40)
    keep = distance < .46
    if not keep.any():
        return
    pose = nom[keep,36:49]
    rounded = gaussian_filter1d(pose,.001*width/dt,axis=0,mode='nearest')
    nom[keep,36:49] += quintic((.26-distance[keep])/.135)[:,None]*(rounded-pose)


def initial_join(nom,t,dt,width):
    if not 0 <= width <= 32:
        raise ValueError('startup blend in milliseconds')
    if not width:return
    dist=np.abs(t-.2)
    mask=dist<.27
    if not mask.any():return
    q=nom[mask,36:58]
    target=gaussian_filter1d(q,.001*width/dt,axis=0,mode='nearest')
    nom[mask,36:58]+=quintic((.14-dist[mask])/.07)[:,None]*(target-q)

def prepare(nom,t,dt,kinematics,ctrl):
    approach(nom,t,dt,ctrl.pregrasp_ms)
    reach(nom,t,dt,getattr(ctrl,'reach_ms',0.))
    join_free(nom,t,dt,getattr(ctrl,'quiet_ms',0.))
    relax_free(nom,t,dt,getattr(ctrl,"free_ms",0.))
    initial_join(nom,t,dt,getattr(ctrl,'start_ms',0.))
    from velvet_place import ease_plan
    for time,width in [(5.6,getattr(ctrl,'bridge_ms',0.)),(13.6,getattr(ctrl,'late_ms',0.))]:
        if width:
            ease_plan(nom,t,dt,width,kinematics,center=time,radius=.19)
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
        # Unloaded thumb on the way back from the first transfer. Preserve
        # the original hand-back and clear the pulse before the next grip.
        room=getattr(ctrl,"return_room",0.)
        if room:
            windows+=room*pulse(7.07,7.29,7.49,7.68)
        # Keep extra clearance through the closest pass of the incoming thumb.
        # Ease back before contact, without changing the loaded CMC offset.
        windows+=getattr(ctrl,"pass_room",0.)*pulse(11.50,11.64,11.74,11.86)
        windows+=ctrl.spare_last*pulse(11.43,11.67,12.36,12.63)
        # Both paths preserve the planned tripod. Start after touchdown,
        # leaving the initial closing velocity independent of these gains.
        windows+=getattr(ctrl,'hold_room',0.)*pulse(12.12,12.26,12.40,12.59)
        windows+=getattr(ctrl,'rest_room',0.)*pulse(27.94,28.20,28.45,28.73)
        windows+=getattr(ctrl,"palm_room",0.)*pulse(10.19,10.40,10.49,10.64)
        windows+=getattr(ctrl,"carry_room",0.)*pulse(3.88,4.28,4.93,5.20)
        # Keep the original grip acquisition. Move away from the palm only
        # while carrying the lifted roll past its closest approach.
        windows+=getattr(ctrl,'carry_lift',0.)*pulse(3.12,3.37,3.71,3.98)
        # Keep the loaded tripod stationary to first order during the
        # closest pass of the thumb base at the end of the lift.
        windows+=getattr(ctrl,"lift_room",0.)*pulse(4.35,4.63,4.88,5.08)
        # Match the early and late close passes. Return to the original
        # abduction request before payout and before final withdrawal.
        cradle=getattr(ctrl,"cradle_room",0.)
        if cradle:
            windows+=cradle*(pulse(.90,1.25,5.31,5.52)+pulse(26.50,26.85,28.43,28.70))
        windows+=getattr(ctrl,"release_room",0.)*pulse(23.85,24.10,24.29,24.60)
        windows+=getattr(ctrl,"finish_room",0.)*pulse(27.31,27.64,28.00,28.42)
        windows+=ctrl.raise_clear*pulse(4.77,5.09,5.36,5.59)
        windows+=ctrl.hold_clear*pulse(21.12,21.88,22.85,23.49)
        windows+=ctrl.last_clear*pulse(12.93,13.29,13.78,14.20)
        windows+=getattr(ctrl,"thumb_space",0.)*pulse(.75,1.22,27.95,28.42)
        # Extra CMC abduction in degrees outside the close pass under the
        # arm. Keep the previous trajectory in the constrained withdrawal.
        room=getattr(ctrl,'palm_sweep',0.)
        if room:
            windows+=room*(pulse(.62,1.12,9.83,10.390)+pulse(10.76,11.02,28.31,28.62))
        reserve(points,clock,kinematics,-windows,arm_weight=ctrl.bias_weight or .17)
    else:
        reserve(points,clock,kinematics,turn,arm_weight=ctrl.bias_weight or .75)
    correction=points[:,29:49]-nom[idx,29:49]
    nom[:,29:49]+=CubicSpline(clock,correction)(t)
