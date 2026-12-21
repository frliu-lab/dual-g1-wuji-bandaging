"""Only render after both complete trials and paired comparisons pass."""
import argparse
from axis_release import run, job
from canopy_evidence import certify as verify

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('key')
    p.add_argument('--render',action='store_true')
    p.add_argument('--local-reference',action='store_true')
    args = p.parse_args()
    from nip_release import folder
    for case in (args.key,args.key+'Half'):
        if not (folder/(case+'_cmc.json')).exists():
            job('bower_surface',case)
    job('catch_mesh',args.key)
    run(args.key,args.render,args.local_reference,review=verify,movie='canopy_movie')
    if args.render and args.local_reference:
        job('canopy_sync',args.key)
