"""Run the earlier physical checks and the whole-motion comparison before rendering."""
import argparse

from axis_release import run, job
from elm_archive import validate
from elm_evidence import BASE, prior, certify, require
from dawn_touch import record
from juniper_contact import run as contact
from nip_release import folder


def release(key, render=False, local=False):
    require(key not in (BASE, prior.BASE), 'need a new paired trial')
    for case in (key, key + 'Half'):
        if not (folder / (case + '_shell.json')).exists():
            job('fir_shell', case)
        if not (folder / (case + '_cmc.json')).exists():
            job('bower_surface', case)
    job('catch_mesh', key)
    contact(key)
    run(key, render, local, review=certify, movie='elm_movie')
    record(key, raw=True)
    if render:
        if local:
            job('elm_sync', key)
        validate(key, local)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('key')
    parser.add_argument('--render', action='store_true')
    parser.add_argument('--local-reference', action='store_true')
    args = parser.parse_args()
    release(args.key, args.render, args.local_reference)
