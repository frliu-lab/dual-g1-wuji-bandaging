"""Render only after the complete two-rate task and transfer review."""
import argparse

from axis_release import run, job
from fir_archive import validate
from fir_evidence import certify
from nip_release import folder


def release(key, render=False, local=False):
    for case in (key, key + 'Half'):
        if not (folder / (case + '_shell.json')).exists():
            job('fir_shell', case)
        if not (folder / (case + '_cmc.json')).exists():
            job('bower_surface', case)
    job('catch_mesh', key)
    run(key, render, local, review=certify, movie='fir_movie')
    if render:
        if local:
            job('fir_sync', key)
        validate(key, local)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('key')
    parser.add_argument('--render', action='store_true')
    parser.add_argument('--local-reference', action='store_true')
    args = parser.parse_args()
    release(args.key, args.render, args.local_reference)
