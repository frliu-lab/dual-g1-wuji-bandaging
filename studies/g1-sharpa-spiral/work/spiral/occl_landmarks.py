"""Additional operator-left detections for a fixed 720p monocular excerpt.
Only image-based proposals can add observations. Multiple crops of the
same frame are correlated, not independent depth measurements.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import sys
import auto_landmarks as a

BASE = a.DEST
DEST = a.ROOT/'occl'/'landmarks.npz'
COLUMNS = ('frame','view','category','pixels','world')
# Centre x,y; size; angle; enhancement; mirror. Extra regions focus on
# fingertips visible along both edges of the patient's wrapped forearm.
EXTRA = [
    (x,y,size,degrees,contrast,flip)
    for x,y,size in ((784,446,368),(733,437,460),(821,305,438))
    for degrees in (0,70,-75,146)
    for contrast,flip in ((2,1),(1,1),(2,0))
] + [
    (x,y,size,degrees,contrast,flip)
    for x,y,size in ((778,446,510),(731,476,405),(750,419,588))
    for degrees in (12,114,-36,-122)
    for contrast,flip in ((0,0),(1,0),(0,1))
]


def extract(old,start=0):
    sys.path.insert(0,str(a.HERE/'vision'))
    import cv2
    import mediapipe as mp
    cv2.setNumThreads(1)
    v = cv2.VideoCapture(str(a.SOURCE))
    frames = []
    for k in range(a.T):
        okay,frame = v.read()
        if not okay:
            raise ValueError('Missing video frames')
        if not old['observed'][k,1]:
            frames.append((k,frame))
    v.release()
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(a.MODEL)),
        num_hands=1,min_hand_detection_confidence=.075,min_hand_presence_confidence=.11)
    mats = [a.matrix(*view[:4],output=352) for view in EXTRA]
    def worker(chunk):
        contrast = cv2.createCLAHE(clipLimit=2.8,tileGridSize=(5,5))
        records = []
        with mp.tasks.vision.HandLandmarker.create_from_options(options) as det:
            for k,image in chunk:
                for j,(m,r) in enumerate(mats[start:],start):
                    _,_,_,_,kind,flip = EXTRA[j]
                    roi = cv2.warpAffine(image,m,(352,352),borderMode=cv2.BORDER_REPLICATE)
                    if flip:
                        roi = cv2.flip(roi,1)
                    if kind==0:
                        roi = cv2.cvtColor(roi,cv2.COLOR_BGR2RGB)
                    elif kind==1:
                        roi = cv2.cvtColor(roi,cv2.COLOR_BGR2RGB)
                        lab = cv2.cvtColor(roi,cv2.COLOR_RGB2LAB)
                        lab[:,:,0] = contrast.apply(lab[:,:,0])
                        roi = cv2.cvtColor(lab,cv2.COLOR_LAB2RGB)
                    else:
                        gray = cv2.cvtColor(roi,cv2.COLOR_BGR2GRAY)
                        lo,hi = np.percentile(gray[::4,::4],[4.,95.])
                        gray = np.clip((gray-lo)*(205./max(hi-lo,10.))+22.,0,255).astype(np.uint8)
                        roi = cv2.cvtColor(contrast.apply(gray),cv2.COLOR_GRAY2RGB)
                    result = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=roi))
                    for image_uv,metric,side in zip(result.hand_landmarks,result.hand_world_landmarks,
                                                    result.handedness,strict=True):
                        uv = np.array([(p.x,p.y) for p in image_uv])*352.
                        world = np.array([(p.x,p.y,p.z) for p in metric])
                        sign = 1 if side[0].category_name=='Right' else -1
                        if flip:
                            sign *= -1
                            uv[:,0] = 351.-uv[:,0]
                            world[:,0] *= -1
                        pixels,xyz = a.project_back(uv,world,m,r)
                        records.append((k,len(a.VIEWS)+j,sign*side[0].score,pixels,xyz))
        return records
    with ThreadPoolExecutor(max_workers=3) as pool:
        records = sum(pool.map(worker,[frames[i::3] for i in range(3)]),[])
    records.sort(key=lambda row:row[:2])
    return dict(zip(COLUMNS,map(np.asarray,zip(*records)),strict=True))


def read():
    with np.load(BASE,allow_pickle=False) as z:
        old={k:z[k] for k in z.files}
    if old['video_sha256']!=a.digest(a.SOURCE) or old['model_sha256']!=a.digest(a.MODEL):
        raise ValueError('Mismatched baseline')
    return old


def eligible(z):
    p=z['pixels']
    _,s,e=a.admissible(z,1)
    w=p[:,0]; m=p[:,9]; t=p[:,[4,8,12,16,20]].mean(axis=1); c=p.mean(axis=1)
    b=a.lengths(z['world'][:,1:]-z['world'][:,a.PARENTS])
    # Use only the arc below the forearm. This excludes a static patient
    # wrist at top right and false sleeve-button detections at bottom left.
    ok=(~z['observed'][z['frame'],1] & (w[:,0]>666)&(w[:,0]<934)
        &(w[:,1]>300)&(w[:,1]<585)&(m[:,1]>380)&(m[:,1]<600)
        &(c[:,1]>415)&(c[:,1]<588)&(c[:,0]>642)&(c[:,0]<890)
        &(t[:,0]<w[:,0]+15)&(s>720)&(s<3850)&(e<28)
        &(b.min(axis=1)>.003)&(b.max(axis=1)<.13)&(abs(z['category'])>.60))
    return ok


def recover(z):
    p=z['pixels']; w=z['world']; f=z['frame']; label=z['category']
    valid=eligible(z)
    candidates=np.flatnonzero(valid&(label<-.63))
    additions={}
    for k in np.unique(f[candidates]):
        now=np.flatnonzero(valid&(f==k))
        nearby=np.flatnonzero(valid&(abs(f-k)<=2)&(f!=k)&(label<-.63))
        existing=np.flatnonzero(z['observed'][:,1]&(abs(np.arange(a.T)-k)<=2))
        scores=[]
        for i in now[label[now]<-.63]:
            d=a.rms_distance(p[i],p[now]); d3=a.rms_distance(w[i],w[now])
            group=now[(d<38)&(d3<.034)]
            votes=group[label[group]<-.63]
            near=np.concatenate((p[nearby],z['measured_uv'][existing,1]))
            match=a.rms_distance(p[i],near)
            temporal=np.min(match,initial=1.e6)
            if len(votes)<2 and temporal>36.:
                continue
            if len(group)==1 and (temporal>26. or label[i]>-.85):
                continue
            score=(min(len(votes),6)+min(len(group),6)*.3
                   +2.*np.exp(-.5*(temporal/35.)**2)-label[i])
            scores.append((score,i,votes))
        if scores:
            score,i,votes=max(scores,key=lambda item:item[0])
            additions[k]=(i,votes,min(.5,.045*score))
    return additions


def solve(old,extra):
    z={k:v.copy() for k,v in old.items()}
    order=np.lexsort((extra['view'],extra['frame']))
    for k in COLUMNS:
        z[k]=np.concatenate([z[k],extra[k][order]])
    z['views']=np.vstack([np.column_stack([old['views'],np.zeros(len(old['views']))]),EXTRA])
    z['baseline_sha256']=a.digest(BASE)
    z['added_left']=np.zeros(a.T,bool)
    from occl_identity import has_support
    # Reject weak multi-crop clusters whose average conflicts with neighbours.
    # Freeze the old observation mask so a guess never validates another guess.
    found=recover(z)
    valid=eligible(z)&(z['category']<-.63)
    frame=z['frame']
    veto=[]
    for k,(_,votes,_) in found.items():
        local=valid&(abs(frame-k)<=2)&(frame!=k)
        seen=old['observed'][:,1]&(abs(np.arange(a.T)-k)<=2)
        neighbors=np.concatenate([z['pixels'][local],old['measured_uv'][seen,1]])
        if not has_support(z['pixels'][votes],neighbors):
            veto.append(k)
    z['qa_veto']=np.asarray(veto,dtype=int)
    for k,(i,votes,score) in found.items():
        uv=z['pixels'][votes].mean(axis=0)
        if k in z['qa_veto'] or np.ptp(uv[:,0])<80. or uv[:,1].max()>607.:
            continue
        z['measured_xyz'][k,1]=z['world'][votes].mean(axis=0)
        z['measured_uv'][k,1]=uv
        z['confidence'][k,1]=score
        z['chosen'][k,1]=i
        z['support'][k,1]=len(votes)
        z['observed'][k,1]=True
        z['added_left'][k]=True
    z['xyz'][:,1],z['uv'][:,1],z['orientation_observed'][:,1]=a.reconstruct(
        z['measured_xyz'][:,1],z['measured_uv'][:,1],z['confidence'][:,1],return_mask=True)
    return z


def validate(z,old):
    if (not np.array_equal(z['observed'],z['chosen']>=0)
        or not np.array_equal(z['observed'],z['confidence']>0)
        or not np.isfinite(z['xyz']).all() or not np.isfinite(z['uv']).all()
        or not np.array_equal(z['added_left'],z['observed'][:,1]&~old['observed'][:,1])):
        raise ValueError('Invalid hand track or provenance')
    for k in ('xyz','uv','observed','confidence','chosen','support','measured_xyz',
              'measured_uv','orientation_observed'):
        if not np.array_equal(z[k][:,0],old[k][:,0],equal_nan=True):
            raise ValueError('Right hand must stay frozen')
    idx=np.flatnonzero(z['added_left'])
    selected=z['chosen'][idx,1]
    if not np.array_equal(z['frame'][selected],idx) or not (z['category'][selected]<-.63).all():
        raise ValueError('No direct left visual detection')


def run(reuse=False):
    old=read()
    if reuse:
        with np.load(DEST,allow_pickle=False) as inp:
            if inp['baseline_sha256']!=a.digest(BASE) or not np.array_equal(
                    inp['views'][len(a.VIEWS):],EXTRA):
                raise ValueError('Incompatible detection cache')
            extra={k:inp[k][len(old['frame']):] for k in COLUMNS}
    else:
        extra=extract(old)
    z=solve(old,extra)
    validate(z,old)
    a.summary(z)
    DEST.parent.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(DEST,**z)


def self_test():
    """Exercise cached assembly and negative cases without overwriting data."""
    import unittest
    old=read()
    with np.load(DEST,allow_pickle=False) as inp:
        z={k:inp[k] for k in inp.files}
    extra={key:z[key][len(old['frame']):] for key in COLUMNS}

    class TestRecovery(unittest.TestCase):
        def test_replay(self):
            output=solve(old,extra)
            validate(output,old)
            self.assertEqual(set(output),set(z))
            for k,v in output.items():
                np.testing.assert_array_equal(v,z[k],err_msg=k)

        def test_right_immutable(self):
            copy=dict(z,xyz=z['xyz'].copy())
            copy['xyz'][0,0,3,1]+=.0001
            with self.assertRaisesRegex(ValueError,'Right hand'):
                validate(copy,old)

        def test_negative_veto(self):
            self.assertFalse(z['added_left'][z['qa_veto']].any())
            self.assertTrue(z['added_left'].any())

        def test_loss_of_visual_evidence(self):
            categories=z['category'].copy()
            categories[~old['observed'][z['frame'],1]]=0.
            self.assertFalse(recover(dict(z,category=categories)))

        def test_no_frame_substitution(self):
            k=np.flatnonzero(z['added_left'])[0]
            copy=dict(z,chosen=z['chosen'].copy())
            copy['chosen'][k,1]=z['chosen'][np.flatnonzero(z['added_left'])[1],1]
            with self.assertRaisesRegex(ValueError,'direct left'):
                validate(copy,old)

        def test_missing_poses_have_no_confidence(self):
            missing=~z['observed']
            self.assertTrue(missing.any())
            self.assertTrue((z['confidence'][missing]==0).all())
            self.assertFalse(z['orientation_observed'][missing].any())
            self.assertTrue((z['chosen'][missing]==-1).all())
            self.assertTrue(np.isnan(z['measured_uv'][missing]).all())
            self.assertTrue(np.isnan(z['measured_xyz'][missing]).all())

    suite=unittest.defaultTestLoader.loadTestsFromTestCase(TestRecovery)
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        raise SystemExit(1)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    options=parser.add_mutually_exclusive_group()
    options.add_argument('--reuse',action='store_true')
    options.add_argument('--self-test',action='store_true')
    args=parser.parse_args()
    if args.self_test:
        self_test()
    else:
        run(args.reuse)
