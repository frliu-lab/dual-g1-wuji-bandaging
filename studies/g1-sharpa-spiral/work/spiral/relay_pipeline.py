"""One entry point for the fixed spiral excerpt. Private comparisons stay local."""
import os
import argparse
import subprocess
import sys
from pathlib import Path
from relay_plan import CONTROLS as CONTROL,PROFILES,OUT,FEED,LM,QFILE,SOURCE,sha
from relay_accept import protection,read,require


def job(tool,*args):
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    subprocess.run([sys.executable,'-u',str(Path(__file__).with_name(tool+'.py')),*args],
                   check=True,env=env)


def verify(key):
    case=FEED/(key+'_verified')
    report=read(OUT/(key+'_results.json'))
    require(report['passed'] and report['baseline_files']==protection()
            and report['case']==key and sha(LM)==report['landmarks_sha256']
            and sha(SOURCE)==report['source_sha256'] and sha(QFILE)==report['mapping_sha256']
            and sha(FEED/(key+'_ref.npz'))==report['ref_sha256'],'inconsistent experiment')
    job('relay_movie',key,'--verify-only')
    from relay_focus import provenance,FILE,LOG
    _,master,decision=provenance(key)
    require(all(report[k]==v for k,v in decision.items() if k!='checks'),'inconsistent paired decision')
    for r,d in zip(report['checks'],decision['checks'],strict=True):
        require(all(r[k]==v for k,v in d.items()),'inconsistent run')
    focus=read(case/LOG)
    require(focus['local_only'] and focus['frames']==200 and focus['fps']==25 and
            focus['sha256']==sha(case/FILE) and focus['simulation_ticks']==master['body_frame_indices'][140:340]
            and focus['landmarks_sha256']==sha(LM) and focus['source_sha256']==sha(SOURCE),'focus mismatch')
    print('Verified controller, reference, media and result files',key)


def main(key,check=False):
    if check:
        verify(key)
        return
    if any((FEED/(key+suffix)).exists() for suffix in ('.npz','Half.npz','_verified','_auto.json')):
        raise FileExistsError('Existing case retained. Use --verify-only or a clean trial folder.')
    if not LM.exists() or QFILE.exists():
        raise FileExistsError('Requires previous visual detections and unused relay output path.')
    OUT.mkdir(exist_ok=True)
    pinned=protection()
    job('occl_landmarks','--self-test')
    parent=[CONTROL[key][0]] if key in CONTROL else []
    job('relay_plan','--map',*parent,key)
    job('relay_trials',key,'--jobs','2')
    job('relay_quality',key)
    require(read(OUT/'candidates.json')[0]['eligible'],'kinematic screen')
    job('relay_trials',key,'--audit','--jobs','1')
    for stage in ('relay_accept','relay_results','relay_movie','relay_focus'):
        job(stage,key)
    verify(key)
    job('relay_player',key)
    require(pinned==protection(),'control change')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('case',choices=sorted(PROFILES))
    p.add_argument('--verify-only',action='store_true')
    a=p.parse_args()
    main(a.case,a.verify_only)
