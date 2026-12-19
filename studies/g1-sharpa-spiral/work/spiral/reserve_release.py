"""Verify both simulations and all earlier gates before rendering the comparison."""
import argparse
from axis_release import run
from reserve_check import verify

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('key')
    p.add_argument('--render',action='store_true')
    p.add_argument('--local-reference',action='store_true')
    args = p.parse_args()
    run(args.key,args.render,args.local_reference,review=verify,movie='reserve_movie')

