"""Single-view, two-hand reconstruction for the 1280 x 720 spiral excerpt.

World landmarks are model estimates in metres relative to the wrist. A
single uncalibrated view does not give the room position of either hand.
The fixed image regions describe camera framing only. No robot motion,
grasp schedule, human keyframes or angle estimates are read here.
"""
import argparse
import hashlib
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] / "outputs" / "video_retarget"
SOURCE = ROOT / "forearm_spiral_75s_83s.mp4"
DEST = ROOT / "auto" / "landmarks.npz"
MODEL = HERE / "hand.task"
T = 200
FPS = 25
# centre x, y, square side, rotation in degrees, local contrast
VIEWS = [
    (661, 342, 736, ang, enhance)
    for ang in (0, 90, -90, 180, 42, -42)
    for enhance in (False, True)
] + [
    (538, 339, 587, ang, enhance)
    for ang in (0, 118, -54)
    for enhance in (False, True)
] + [
    (782, 395, 541, ang, enhance)
    for ang in (0, -95, -132, 49, 168)
    for enhance in (False, True)
] + [
    (778, 485, 398, ang, enhance)
    for ang in (0, -118)
    for enhance in (False, True)
]
# One parent per MP bone, child indices 1..20 in order.
PARENTS = np.array([0,1,2,3,0,5,6,7,0,9,10,11,0,13,14,15,0,17,18,19])


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def matrix(cx,cy,side,angle,output=512):
    theta = np.deg2rad(angle)
    c,s = np.cos(theta), np.sin(theta)
    rot = np.array([[c,s],[-s,c]])
    linear = rot*(output/side)
    return np.column_stack([linear, output/2-linear@[cx,cy]]), rot


def project_back(uv, world, transform, rotation):
    """Undo a crop with in-plane rotation, keeping metric hand scale."""
    pixels = (uv-transform[:,2]) @ np.linalg.inv(transform[:,:2]).T
    xyz = world - world[0]
    xyz[:,:2] = xyz[:,:2] @ rotation
    return pixels, xyz


def extract():
    sys.path.insert(0,str(HERE/'vision'))
    import cv2
    import mediapipe as mp
    cv2.setNumThreads(1)
    v = cv2.VideoCapture(str(SOURCE))
    if not v.isOpened() or (v.get(3),v.get(4),v.get(5)) != (1280.,720.,FPS):
        raise ValueError("Unexpected excerpt or video clock")
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)), num_hands=3,
        min_hand_detection_confidence=.11, min_hand_presence_confidence=.18,
        min_tracking_confidence=.3)
    contrast = cv2.createCLAHE(clipLimit=2.4,tileGridSize=(10,7))
    mats = [matrix(*view[:-1]) for view in VIEWS]
    records = []
    with mp.tasks.vision.HandLandmarker.create_from_options(options) as det:
        for k in range(T):
            ok,img = v.read()
            if not ok:
                raise ValueError('Truncated source')
            rgb = cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
            lab = cv2.cvtColor(rgb,cv2.COLOR_RGB2LAB)
            lab[:,:,0] = contrast.apply(lab[:,:,0])
            enhanced = cv2.cvtColor(lab,cv2.COLOR_LAB2RGB)
            for j,(m,r) in enumerate(mats):
                roi = cv2.warpAffine(enhanced if VIEWS[j][-1] else rgb,m,(512,512),
                                     borderMode=cv2.BORDER_REPLICATE)
                result = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=roi))
                for image,metric,side in zip(result.hand_landmarks,result.hand_world_landmarks,
                                              result.handedness, strict=True):
                    uv = np.array([(p.x,p.y) for p in image])*512.
                    world = np.array([(p.x,p.y,p.z) for p in metric])
                    pixels, xyz = project_back(uv,world,m,r)
                    side = side[0]
                    sign = 1 if side.category_name == 'Right' else -1
                    records.append((k,j,sign*side.score,pixels,xyz))
            if k%25 == 24:
                print(k+1,'frames,',len(records),'detections',flush=True)
    if v.read()[0]:
        raise ValueError('Unexpected extra frames')
    v.release()
    return dict(zip(('frame','view','category','pixels','world'),
                    map(np.asarray,zip(*records)),strict=True),
                video_sha256=digest(SOURCE),model_sha256=digest(MODEL),
                mediapipe=mp.__version__,opencv=cv2.__version__,views=np.array(VIEWS))



def lengths(vec):
    return np.linalg.norm(vec,axis=-1)


def unit(vec):
    n = lengths(vec)
    if not np.isfinite(n).all() or n.min() < 1e-8:
        raise ValueError('Degenerate landmark vector')
    return vec/n[...,None]


def palm_basis(xyz):
    """A proper 3D rotation in both hands, with the transverse axis radial."""
    side = unit(xyz[...,5,:]-xyz[...,17,:])
    axis = xyz[...,9,:]-xyz[...,0,:]
    normal = unit(np.cross(side,axis))
    fwd = np.cross(normal,side)
    return np.stack([side,fwd,normal],axis=-1)


def admissible(data,side):
    """Reject patient and side-confused detections in this fixed camera."""
    p,w = data['pixels'],data['world']
    wrist = p[:,0]
    middle = p[:,9]
    tip = p[:,[4,8,12,16,20]].mean(axis=1)
    center = p[:,[0,5,9,13,17]].mean(axis=1)
    bone = lengths(w[:,1:]-w[:,PARENTS])
    pr = p-p.mean(axis=1,keepdims=True)
    wr = w[:,:,:2]-w[:,:,:2].mean(axis=1,keepdims=True)
    scale = (pr*wr).sum(axis=(1,2))/np.maximum((wr**2).sum(axis=(1,2)),1.e-9)
    error = np.sqrt((lengths(pr-scale[:,None,None]*wr)**2).mean(axis=1))
    # MP's output is wrist-relative. The crop transform must preserve
    # directions in the image even when perspective isn't exactly affine.
    valid = (np.isfinite(p).all(axis=(1,2)) & np.isfinite(w).all(axis=(1,2))
             & (bone.min(axis=1)>.004) & (bone.max(axis=1)<.14)
             & (scale>700.) & (scale<5700.) & (error<45.)
             & (wrist[:,1]>55) & (wrist[:,1]<605)
             & (middle[:,1]>110) & (middle[:,1]<632))
    # Both sleeved wrists enter from above. Proposals running up through
    # the wrapped forearm often duplicate the other hand after cropping.
    valid &= (middle[:,1] > wrist[:,1]-40)
    if side==0: # operator right enters from screen left
        valid &= ((data['category']>.58) & (wrist[:,0]>264) & (wrist[:,0]<663)
                  & (center[:,0]<680) & (tip[:,0]>wrist[:,0]+28))
    elif side==1: # operator left under the forearm or passing behind it
        valid &= ((data['category']<-.58) & (wrist[:,0]>630) & (wrist[:,0]<994)
                  & (center[:,0]>650) & (center[:,0]<974)
                  & (tip[:,0]<wrist[:,0]+5))
    else:
        raise ValueError('Unknown hand')
    return valid,scale,error


def rms_distance(a,b):
    return np.sqrt((lengths(a-b)**2).mean(axis=-1))


def select(data,side):
    """Score same-frame agreement then find smooth tracks across gaps.

    The tracker can leave any frame unassigned. Detections are never
    reassigned to the opposite hand or shared across hands.
    """
    valid,scale,error = admissible(data,side)
    w,p = data['world'],data['pixels']
    confidence = abs(data['category'])
    frame,view = data['frame'],data['view']
    ids = np.flatnonzero(valid)
    if not len(ids):
        raise ValueError('No plausible operator hand detections')
    agreement = np.zeros(len(frame))
    counts = np.zeros(len(frame),int)
    clusters = {}
    for k in np.unique(frame[ids]):
        ii = ids[frame[ids]==k]
        d2 = rms_distance(p[ii,None],p[None,ii])
        d3 = rms_distance(w[ii,None],w[None,ii])
        weight = np.exp(-.5*((d2/53.)**2+(d3/.024)**2))
        for j in range(len(ii)):
            # At most one corroborating proposal per independent crop.
            ranked = np.argsort(weight[j])[::-1]
            _,unique = np.unique(view[ii[ranked]],return_index=True)
            rows = ranked[unique]
            good = rows[weight[j,rows]>.40]
            group = ii[good]
            i = ii[j]
            val = weight[j,good]**2
            counts[i] = len(group)
            agreement[i] = val.sum()
            clusters[i] = (group,val)
    quality = ((.24+.76*(1-np.exp(-np.maximum(0.,agreement-1.)/2.5)))
               *np.exp(-.25*(error/23.)**2) * confidence)
    # One path per hand. The transition compares all landmarks in the
    # original image as well as the recovered metric pose and size.
    score = np.zeros(len(frame))
    parent = np.full(len(frame),-1,dtype=int)
    for k in np.unique(frame[ids]):
        now = ids[frame[ids]==k]
        previous = ids[(frame[ids]<k)&(frame[ids]>=k-12)]
        older = ids[frame[ids]<k-12]
        if len(older):
            previous = np.append(previous,older[np.argmax(score[older])])
        reward = 1.3*quality[now]-.05
        score[now] = reward
        if not len(previous):
            continue
        dt = np.sqrt(k-frame[previous])[None,:]
        im = rms_distance(p[now,None],p[None,previous])/(55.*dt)
        m = rms_distance(w[now,None],w[None,previous])/(.024*dt)
        sz = np.log(scale[now,None]/scale[None,previous])/(.40*dt)
        cost = np.minimum(1.05,.22*im**2+.15*m**2+.055*sz**2)
        net = score[previous][None,:]-cost
        pos = net.argmax(axis=1)
        best = net[np.arange(len(now)),pos]
        score[now] += np.maximum(0.,best)
        parent[now[best>0.]] = previous[pos[best>0.]]
    path = []
    i = ids[np.argmax(score[ids])]
    while i >= 0:
        path.append(i)
        i = parent[i]
    indices = np.asarray(path[::-1])
    xyz = np.full((T,21,3),np.nan)
    uv = np.full((T,21,2),np.nan)
    trust = np.zeros(T)
    chosen = np.full(T,-1,int)
    support = np.zeros(T,int)
    for i in indices:
        k = frame[i]
        near = indices[(np.abs(frame[indices]-k)<=3)&(indices!=i)]
        local = np.min(rms_distance(p[near],p[i])/np.sqrt(abs(frame[near]-k)),initial=1.e6)
        if local>82. or counts[i]==1 and local>38.:
            continue
        group,val = clusters[i]
        weights = val*quality[group]
        xyz[k] = np.average(w[group],axis=0,weights=weights)
        uv[k] = np.average(p[group],axis=0,weights=weights)
        trust[k] = quality[i]*np.exp(-.12*(local/43.)**2)
        chosen[k] = i
        support[k] = counts[i]
    return xyz,uv,trust,chosen,support



def interpolate(values,valid,weight,sigma):
    """Smooth the observed knots only, then linearly fill missing spans."""
    ticks = np.flatnonzero(valid)
    flat = values[valid].reshape(len(ticks),-1)
    diff = ticks[:,None]-ticks[None,:]
    kernel = np.exp(-.5*(diff/sigma)**2)*weight[valid][None,:]
    kernel /= kernel.sum(axis=1,keepdims=True)
    smooth = kernel@flat
    result = np.array([np.interp(np.arange(len(valid)),ticks,v) for v in smooth.T]).T
    return result.reshape(values.shape)


def rotation_path(matrices,idx,weights):
    """Find the most supported sequence without one-frame camera flips.

    A short wrong-facing branch can survive averaging around an occlusion.
    Keep a maximum-weight subsequence under a 450 deg/s bound for this
    clip, using elapsed source frames so real turns across gaps survive.
    """
    speed = np.deg2rad(450./FPS)
    best = weights.copy()
    parent = np.full(len(idx),-1,int)
    for i in range(1,len(idx)):
        trace = np.einsum('ij,nij->n',matrices[i],matrices[:i])
        angle = np.arccos(np.clip((trace-1.)*.5,-1.,1.))
        allowed = np.flatnonzero(angle<=speed*(idx[i]-idx[:i]))
        if len(allowed):
            # Penalize an isolated excursion to an inverted palm and back.
            scores = best[:i]-.5*(angle/np.deg2rad(90.))**2
            p = allowed[np.argmax(scores[allowed])]
            if scores[p]<=0.:
                continue
            parent[i] = p
            best[i] += scores[p]
    take = np.zeros(len(idx),bool)
    i = np.argmax(best)
    while i>=0:
        take[i] = True
        i = parent[i]
    return take


def reconstruct(points,pixels,confidence,return_mask=False):
    """Interpolate metric rotations and articulation independently.

    Use a constant robust subject size for each bone. Interpolating global
    XYZ between two rotated hands directly can collapse an entire finger.
    """
    from scipy.spatial.transform import Rotation,Slerp
    ok = confidence>0
    idx = np.flatnonzero(ok)
    if len(idx)<4:
        raise ValueError('Not enough evidence to interpolate one hand')
    basis = palm_basis(points[ok])
    # Smooth only within a short neighbourhood of visible orientations.
    times = idx[:,None]-idx[None,:]
    kernel = np.exp(-.5*(times/1.55)**2)*confidence[ok][None,:]
    mean = np.einsum('nt,tij->nij',kernel/kernel.sum(axis=1,keepdims=True),basis)
    u,_,v = np.linalg.svd(mean)
    u[:,:,2] *= np.linalg.det(u@v)[:,None]
    keep = rotation_path(u@v,idx,confidence[ok])
    idx = idx[keep]
    if len(idx)<4:
        raise ValueError('Not enough consistent palm orientations')
    rotation = Rotation.from_matrix((u@v)[keep])
    interp = Slerp(idx,rotation)(np.clip(np.arange(len(ok)),idx[0],idx[-1])).as_matrix()
    bones = points[:,1:] - points[:,PARENTS]
    local = np.full_like(bones,np.nan)
    local[ok] = unit(bones[ok])@basis
    bone_size = np.median(lengths(bones[ok]),axis=0)
    smooth = unit(interpolate(local,ok,confidence,2.1))
    world = (smooth*bone_size[None,:,None])@interp.transpose(0,2,1)
    result = np.zeros_like(points)
    for i,parent in enumerate(PARENTS):
        result[:,i+1] = result[:,parent]+world[:,i]
    uv = interpolate(pixels,ok,confidence,1.45)
    if return_mask:
        return result,uv,np.isin(np.arange(len(ok)),idx)
    return result,uv


def gaps(ok):
    changes = np.flatnonzero(np.diff(np.r_[False,~ok,False])).reshape(-1,2)
    return changes.tolist()


def summary(out):
    for h,name in enumerate(('right','left')):
        ok = out['observed'][:,h]
        w = out['confidence'][ok,h]
        error = rms_distance(out['xyz'][ok,h],out['measured_xyz'][ok,h])
        pixels = rms_distance(out['uv'][ok,h],out['measured_uv'][ok,h])
        print(name,'observed',int(ok.sum()),'multi-view',int((out['support'][:,h]>=2).sum()),
              'trust median',round(float(np.median(w)),3),
              'raw-to-regularized median, p95 (mm)',np.round(np.quantile(error,[.5,.95])*1000,2),
              '(px)',np.round(np.quantile(pixels,[.5,.95]),2),
              'missing [first,stop)',gaps(ok),
              'rejected orientation knots',np.flatnonzero(ok&~out['orientation_observed'][:,h]))
    print('simultaneous',int(np.sum(out['observed'].all(axis=1))))


def fit(data):
    sides = [select(data,h) for h in (0,1)]
    solved = [reconstruct(*values[:3],return_mask=True) for values in sides]
    xyz,uv,orientation_observed = [np.stack(arr,axis=1) for arr in zip(*solved)]
    measured_xyz,measured_uv,confidence,chosen,support = [np.stack(a,axis=1) for a in zip(*sides)]
    observed = confidence>0.
    if (not np.isfinite(xyz).all() or not np.isfinite(uv).all() or
            not np.array_equal(observed,chosen>=0) or np.any(confidence>1.) or
            (observed.all(axis=1)&(chosen[:,0]==chosen[:,1])).any()):
        raise ValueError('Invalid or inconsistent hand tracks')
    result = dict(data,xyz=xyz,uv=uv,confidence=confidence,observed=observed,chosen=chosen,
                  support=support,measured_xyz=measured_xyz,measured_uv=measured_uv,
                  orientation_observed=orientation_observed,
                  time_s=np.arange(T)/FPS,fps=FPS,sides=np.array(['right','left']),
                  coordinates='wrist origin, camera x right y down, relative z, estimated m')
    summary(result)
    return result


def run(reuse=False):
    if reuse:
        with np.load(DEST,allow_pickle=False) as z:
            data = {k:z[k] for k in ('frame','view','category','pixels','world',
                    'video_sha256','model_sha256','views','opencv','mediapipe')}
        if (data['video_sha256']!=digest(SOURCE) or data['model_sha256']!=digest(MODEL)
                or not np.array_equal(data['views'],VIEWS)):
            raise ValueError("Detection cache refers to a different input")
    else:
        data = extract()
    out = fit(data)
    DEST.parent.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(DEST,**out)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--reuse',action='store_true',help='Reuse local detections after checking input hashes')
    run(p.parse_args().reuse)
