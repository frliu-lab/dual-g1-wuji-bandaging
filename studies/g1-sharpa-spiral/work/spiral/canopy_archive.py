"""Check the public task, surface, motion and video records offline.

Checks archived observations, not a fresh physics run. Use canopy_release for
the solver-based review. Human reference footage is intentionally local.
"""
import hashlib
import sys
import numpy as np
from canopy_evidence import ROOT, BASE, read, verify
from bower_evidence import high_rms

GATES = set('pickup start transfer winding grasp shears thumb retention torque '
            'feedback reserve geometry support equilibrium coupled policy'.split())

def require(valid, field):
    if not valid:
        raise ValueError(field)

def validate(key):
    verify(key)
    paired = read(key+'_record')
    report = read(key+'_canopy')
    require(paired['complete'] and paired['paired_wbc_pass'] and paired['unbroken_tension_check']
            and paired['full_rate_transfer_check'] and len(paired['cases'])==2, 'paired run')
    for i,suffix in enumerate(('', 'Half')):
        name = key+suffix
        ref = report['pairs'][i]['after']['sha256']
        require(ref==paired['cases'][i]['sha256'], 'run digest')
        def data(field):
            record = read(name+'_'+field)
            require(record['sha256']==ref, field+' digest')
            return record
        for run in (BASE,key):
            with np.load(ROOT/(run+'_left'+suffix+'.npz')) as z:
                q = z[run+suffix]
                values = [high_rms(q,w) for w in ((11.70,12.70),(13.44,13.76),(25.24,25.56))]
                print(run+suffix,'fourth handover and both joins, >25 Hz:',np.round(values,3))
        audit = data('audit')
        require(audit['pass'] and set(audit['gates'])==GATES and
                all(v is True for v in audit['gates'].values()), 'complete task')
        require(audit['checked_steps']==(64241,128481)[i] and audit['rigid_pairs']==0
                and audit['min_overlap_ms']>=220, 'integration')
        palm = data('palm')
        require(palm['frames_intersecting']==0 and palm['clear'] and
                (palm['frames'],palm['hz'],palm['pairs_per_frame'])==(16001,500,52),
                'palm mesh')
        require(set(palm['installation'])=={'left_thumb_CMC_VL','right_thumb_CMC_VL'},
                'mounting exceptions')
        dense = data('dense')
        require(dense['clear'] and dense['samples']==16001 and dense['hz']==500
                and not any(v['crossings_by_link'] for v in dense['hands'].values()),'hand/web')
        require(data('hands')['hand_clear'] and data('left')['clear'] and data('right')['clear']
                and max(data('web')['penetration_mm'])==0.
                and data('hub')['full']['over_0p01mm']==0, 'hand / roll / cloth')
        frames = 0
        for block in data('self')['blocks']:
            mesh = block['mesh']
            require(block['start']==frames and mesh['stride_500hz']==1 and
                    all(mesh[s]['frames_intersecting']==0 for s in ('interdigit','opposite')),
                    'hand self-contact')
            frames += mesh['frames']
        require(frames==16001,'self-contact coverage')
        print(name, len(GATES),'task checks,',frames,'poses,',audit['checked_steps'],'physics steps')
    for label,filename,n in [('grip','Grip.mp4',370),('robot','G1_Sharpa_spiral.mp4',800)]:
        qa = read(key+'_verified/'+label+'_checks')
        if label=='grip':
            require(qa['trial']==key and qa['baseline']==BASE and qa['jerk_hz']==[2000,4000]
                    and qa['displayed_dt_ms']==.5 and qa['tension_hz']==[2000,4000],
                    'comparison metadata')
            for role in ('before','after'):
                runs = qa[role]['native']
                require(len(runs)==2, 'comparison rates')
                for i,view in enumerate(runs):
                    pair = report['pairs'][i]
                    require(view['hz']==(2000,4000)[i] and view['min_N']==pair[role]['min_N']
                            and view['gap_mm']==pair[role]['gap_mm']
                            and view['gap_s']==pair[role]['gap_s']
                            and abs(view['right_index_mm']-pair[role]['path_mm'][1])<1.e-9
                            and view['peak']==pair[role+'_native'], 'comparison chart data')
        rows = qa['files'] if isinstance(qa,dict) else qa
        item, = [r for r in rows if r['file']==filename]
        path = ROOT/(key+'_verified')/filename
        require(item['frames']==n and item['fps']==25 and item['min_panel_mean']>40.
                and item['min_panel_std']>10. and
                hashlib.sha256(path.read_bytes()).hexdigest()==item['sha256'], filename)
        print(filename,n,'frames verified')

if __name__=='__main__':
    validate(sys.argv[1])
