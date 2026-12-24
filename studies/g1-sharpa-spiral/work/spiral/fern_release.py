"""Certify both independent runs against rdfl4 and the pre-rebound covc2."""
import argparse
import json
from pathlib import Path

from ash_archive import validate
from axis_release import run, job
from dawn_touch import record
from fern_evidence import BASE, certify, require, verify
from fern_motion import check as verify_contact
from fern_wrist import check as verify_wrist
from juniper_contact import run as contact
from nip_release import folder


def check_archive(key, local=False):
    validate(key, local, verify_report=verify, baseline=BASE)
    verify_contact(key)
    verify_wrist(key)
    from fern_tail import verify as verify_tail
    verify_tail(key)
    if local:
        from fern_focus import verify as verify_focus
        from fern_rates import verify as verify_rates
        verify_focus(key)
        verify_rates(key)
    else:
        from fern_movie import verify_badges
        verify_badges(folder, key, False)


def release(key, render=False, local=False):
    require(key not in (BASE, 'covc2', 'bayf4', 'ashu2', 'elmd0'), 'need a new paired trial')
    for case in (key, key+'Half'):
        if not (folder/(case+'_shell.json')).exists():
            job('fir_shell', case)
        if not (folder/(case+'_cmc.json')).exists():
            job('bower_surface', case)
    job('catch_mesh', key)
    contact(key)
    run(key, render, local, review=certify, movie='fern_movie')
    record(key, raw=True)
    verify_contact(key, write=True)
    verify_wrist(key, write=True)
    if render:
        job('fern_tail', key)
        if local:
            job('fern_sync', key)
            job('fern_focus', key)
            job('fern_rates', key)
        check_archive(key, local)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('key')
    parser.add_argument('--render', action='store_true')
    parser.add_argument('--local-reference', action='store_true')
    parser.add_argument('--verify-only', action='store_true')
    parser.add_argument('--sweep', nargs='+', help='Archive all screening outcomes after certification.')
    args = parser.parse_args()
    if args.verify_only:
        check_archive(args.key, args.local_reference)
    else:
        release(args.key, args.render, args.local_reference)
    if args.sweep:
        from ash_sweep import report
        cases = json.loads(Path(__file__).with_name('nip_cases.json').read_text())
        summary = report(cases, args.sweep, args.key, baseline=BASE, suffix='_fern')
        (folder/(args.key+'_sweep.json')).write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
