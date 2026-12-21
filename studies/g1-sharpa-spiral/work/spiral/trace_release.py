"""Only render after both complete trials and paired comparisons pass."""
import argparse
from axis_release import run, job
from trace_check import verify

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('key')
    p.add_argument('--render',action='store_true')
    p.add_argument('--local-reference',action='store_true')
    args = p.parse_args()
    run(args.key,args.render,args.local_reference,review=verify,movie='trace_movie')
    if args.render and args.local_reference:
        job('trace_sync',args.key)
