"""Relay consensus prior for missing left-hand poses in the two-turn clip.

No inferred pose changes the observation labels. Cross-validation starts from
the unsmoothed selected detections and recomputes the hand shape, orientations,
and local motion on every fold. Errors are against monocular detections.
"""
import numpy as np

from auto_landmarks import PARENTS, VIEWS, reconstruct, select, unit


def _period(raw, ok):
    # Independent right-hand timing. Require substantial paired support.
    errors = []
    for lag in range(88, 113):
        both = ok[lag:] & ok[:-lag]
        if both.sum() < 24:
            continue
        delta = raw[lag:][both,1:] - raw[:-lag][both,1:]
        errors.append((np.median(np.linalg.norm(delta,axis=-1).mean(1)), lag))
    return min(errors)[1] if errors else None


def _solve(raw, confidence, period):
    """Estimate missing unit bone directions with a two-turn consensus.

    Average raw and orientation-filtered directions before temporal pooling.
    The former retains abrupt changes, the latter suppresses monocular flips.
    Both time kernels and a weak subject-wide prior use the same training
    knots. No left-hand detection from a removed block enters the fit.
    """
    ok = confidence>0
    knots = np.flatnonzero(ok)
    n = len(ok)
    x = np.full((n,21,3),np.nan)
    x[ok] = raw[ok] - raw[ok,:1]
    base,_ = reconstruct(x,np.zeros((n,21,2)),confidence)
    bones = base[:,1:] - base[:,PARENTS]
    size = np.median(np.linalg.norm(bones[ok],axis=-1),axis=0)
    track = unit(bones)
    measured = unit(x[ok,1:]-x[ok][:,PARENTS])
    vote = .5*(measured+track[ok])
    dt = np.abs(np.arange(n)[:,None]-knots[None,:])
    nearest = dt.min(axis=1)
    sigma = 6.  # 240 ms at 25 Hz
    local = np.exp(-.5*(dt/sigma)**2)
    repeated = .90*np.exp(-.5*((dt-period)/sigma)**2) if period else np.zeros_like(local)
    quality = np.sqrt(confidence[knots])
    weights = (local+repeated+.03)*quality
    mass = weights.sum(axis=1,keepdims=True)
    consensus = ((weights/mass)@vote.reshape(len(knots),-1)).reshape(n,20,3)
    # Taper in from the closest measured pose. Restore each individual
    # phalanx length after blending. Handle exact vector cancellation.
    mix = 1.-np.exp(-.5*(nearest/2.)**2)
    candidate = track+mix[:,None,None]*(consensus-track)
    norm = np.linalg.norm(candidate,axis=-1,keepdims=True)
    segments = unit(np.where(norm>1.e-7,candidate,track))*size[None,:,None]
    fitted = np.zeros_like(base)
    for i,j in enumerate(PARENTS):
        fitted[:,i+1] = fitted[:,j]+segments[:,i]
    alpha = mix*(repeated@quality)/mass[:,0]
    # The resultant length falls when neighbouring directions disagree.
    # These are low IK prior weights, never measured detection confidences.
    agreement = np.linalg.norm(consensus,axis=-1).mean(axis=1)
    evidence = confidence[knots[dt.argmin(axis=1)]]
    prior = .007+agreement*(.066*evidence*np.exp(-nearest/8.)+.045*alpha)
    return fitted,base,prior,alpha,nearest


def _validation(raw, conf, period, proposals=None, block_frames=16, offset=0):
    if not 1 <= block_frames < len(raw) or not 0 <= offset < block_frames:
        raise ValueError('invalid occlusion interval')
    folds = []
    errors = {name:[] for name in ('linear','rotation','cycle')}
    for left in range(-offset,len(raw),block_frames):
        start,stop=max(0,left),min(left+block_frames,len(raw))
        test = np.arange(start,stop)[conf[start:stop]>0]
        if not len(test):
            continue
        train = conf.copy()
        train[start:stop] = 0.
        points = raw
        if proposals is not None:
            # Remove every proposal before tracking. Only unconditional
            # first-pass views were sampled regardless of detection success.
            frame = proposals['frame']
            use = ((frame<start)|(frame>=stop)) & (proposals['view']<len(VIEWS))
            points,_,train,*_ = select({k:v[use] for k,v in proposals.items()},1)
            if train[start:stop].any():
                raise ValueError('a held-out detection entered the track')
        knots = np.flatnonzero(train>0)
        if len(knots)<4:
            raise ValueError('insufficient training data for left-hand blocks')
        result,rotation,*_ = _solve(points,train,period)
        visible = (points[knots]-points[knots,:1]).reshape(len(knots),-1)
        linear = np.stack([np.interp(test,knots,v) for v in visible.T],axis=1)
        truth = raw[test]-raw[test,:1]
        pred = dict(linear=linear.reshape(truth.shape),rotation=rotation[test],cycle=result[test])
        row = dict(start=start,stop=stop,n=len(test))
        for label,p in pred.items():
            err = 1000.*np.linalg.norm((p-truth)[:,1:],axis=-1)
            errors[label].append(err)
            row[label+'_mm'] = float(err.mean())
        folds.append(row)
    scores = {}
    for label,pieces in errors.items():
        e = np.concatenate(pieces)
        scores[label] = dict(mpjpe_mm=float(e.mean()),
                             tips_mm=float(e[:,3::4].mean()),
                             frame_p95_mm=float(np.quantile(e.mean(1),.95)))
    return dict(block_frames=block_frames,folds=folds,scores=scores,
                held_out_frames=int((conf>0).sum()),
                truth='selected raw monocular left detections, wrist excluded, no 3D ground truth',
                train=('selected left track outside each block, right-only period' if proposals is None
                       else 'retrack unconditional left proposals outside each block, right-only period'))


def infer(z):
    """Return a separate left-hand prior. Input arrays are never modified."""
    xyz = np.array(z['xyz'],copy=True)
    raw = np.asarray(z['measured_xyz'],float)
    observed = np.asarray(z['observed'],bool)
    confidence = np.array(z['confidence'],copy=True)
    if (xyz.shape!=(200,2,21,3) or raw.shape!=xyz.shape or confidence.shape!=(200,2)
            or not np.array_equal(observed,confidence>0.) or not np.isfinite(raw[observed]).all()
            or not np.isfinite(confidence).all() or confidence.min()<0. or confidence.max()>1.):
        raise ValueError('invalid two-hand observations')
    period = _period(raw[:,0],observed[:,0])
    left = confidence[:,1].copy()
    missing = ~observed[:,1]
    fitted,_,prior,alpha,distance = _solve(raw[:,1],left,period)
    xyz[missing,1] = fitted[missing]
    confidence[missing,1] = prior[missing]
    metrics = dict(method='relay unit-bone consensus',cycle_frames=period,measured_left=int(observed[:,1].sum()),
                   inferred_left=int(missing.sum()),cycle_weight_gt_01=int((alpha>.1).sum()),
                   max_distance_frames=int(distance.max()),
                   prior_range=[float(prior[missing].min()),float(prior[missing].max())] if missing.any() else [],
                   validation=_validation(raw[:,1],left,period))
    columns = ('frame','view','category','world','pixels')
    if all(k in z for k in columns):
        metrics['validation_retracked'] = _validation(raw[:,1],left,period,{k:z[k] for k in columns})
    return dict(xyz=xyz,confidence=confidence,observed=observed.copy(),metrics=metrics,
                cycle_weight=alpha,nearest_frames=distance)
