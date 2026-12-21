"""Require less fourth-transfer slip and more palm clearance before rendering."""
import argparse

from axis_release import run, job
from juniper_archive import validate
from juniper_evidence import BASE, certify, require
from nip_release import folder


def release(key, render=False, local=False):
    from juniper_contact import run as contact
    require(key != BASE, 'need a new paired trial')
    for case in (key, key + 'Half'):
        if not (folder / (case + '_shell.json')).exists():
            job('fir_shell', case)
        if not (folder / (case + '_cmc.json')).exists():
            job('bower_surface', case)
    job('catch_mesh', key)
    contact(key)
    run(key, render, local, review=certify, movie='juniper_movie')
    if render:
        if local:
            job('juniper_sync', key)
        validate(key, local)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('key')
    parser.add_argument('--render', action='store_true')
    parser.add_argument('--local-reference', action='store_true')
    args = parser.parse_args()
    release(args.key, args.render, args.local_reference)
