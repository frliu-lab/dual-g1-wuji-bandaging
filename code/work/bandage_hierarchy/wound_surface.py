"""A fixed skin point on the upper surface at the manikin's marked cross-section."""
import numpy as np


def upper_skin_point(model,data):
    arm=model.geom("manikin_forearm").id
    basis=data.geom_xmat[arm].reshape(3,3)
    marker=basis.T@(data.geom("wound_target_visual").xpos-data.geom_xpos[arm])
    up=basis.T@np.array([0.,0.,1.])
    up[2]=0.
    if np.linalg.norm(up)<1.e-6: raise ValueError("Upper skin direction is undefined for a vertical forearm")
    return np.r_[model.geom_size[arm,0]*up[:2]/np.linalg.norm(up),marker[2]]


def skin_in_pad(model,data,local_skin):
    arm=model.geom("manikin_forearm").id
    pad=model.geom("dressing_pad_contact").id
    target=data.geom_xpos[arm]+data.geom_xmat[arm].reshape(3,3)@local_skin
    local=data.geom_xmat[pad].reshape(3,3).T@(target-data.geom_xpos[pad])
    separation=np.linalg.norm(np.maximum(np.abs(local)-model.geom_size[pad],0.))
    covered=bool(np.all(np.abs(local[:2])<=model.geom_size[pad,:2]) and
                 abs(abs(local[2])-model.geom_size[pad,2])<=.001)
    return local,float(separation),covered
