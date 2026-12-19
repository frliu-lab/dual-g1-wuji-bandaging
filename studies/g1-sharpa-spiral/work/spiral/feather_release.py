"""Release paired evidence before rendering either human reference or close-ups."""
from axis_release import run
from feather_check import verify

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('key')
    p.add_argument('--render',action='store_true')
    p.add_argument('--local-reference',action='store_true')
    args=p.parse_args()
    run(args.key,args.render,args.local_reference,review=verify,movie='feather_movie')

