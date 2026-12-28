"""Certify both clocks, hand and body motion and the synchronized videos."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import json
from pathlib import Path

from ash_archive import validate
from axis_release import run, job
from dawn_touch import record
from juniper_contact import run as contact
from birch_evidence import BASE, REFERENCES, certify, require, verify
from birch_motion import check as verify_contact
from birch_wrist import check as verify_wrist
from nip_release import folder


def verify_body(key, write=False):
    from birch_body import check
    return check(key, write=write)


def check_archive(key, local=False):
    require(key not in REFERENCES, 'need a new paired trial')
    validate(key, local, verify_report=verify, baseline=BASE)
    verify_contact(key)
    verify_wrist(key)
    verify_body(key)
    from birch_tail import verify as verify_tail
    verify_tail(key)
    from birch_compare import verify as verify_posture
    verify_posture(key)
    if local:
        from birch_focus import verify as verify_focus
        from birch_rates import verify as verify_rates
        verify_focus(key)
        verify_rates(key)
    else:
        from birch_movie import comparison, verify_badges
        import birch_body_movie
        verify_badges(folder, key, False)
        birch_body_movie.verify(key, compare=comparison, robot_only=True)


def release(key, render=False, local=False):
    require(key not in REFERENCES, 'need a new paired trial')
    for case in (key, key+'Half'):
        if not (folder/(case+'_shell.json')).exists():
            job('fir_shell', case)
        if not (folder/(case+'_cmc.json')).exists():
            job('bower_surface', case)
    job('catch_mesh', key)
    contact(key)
    run(key, render, local, review=certify, movie='birch_movie')
    record(key, raw=True)
    verify_contact(key, write=True)
    verify_wrist(key, write=True)
    verify_body(key, write=True)
    if render:
        names = ['birch_tail', 'birch_compare']
        if local:
            names += ['birch_sync', 'birch_rates']
        with ThreadPoolExecutor(max_workers=4) as pool:
            tasks = [pool.submit(job, module, key) for module in names]
            if local:
                tasks[names.index('birch_sync')].result()
                tasks.append(pool.submit(job, 'birch_focus', key))
            else:
                tasks.append(pool.submit(job, 'birch_body_movie', key, '--robot-only'))
            for task in tasks:
                task.result()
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
        summary = report(cases, args.sweep, args.key, baseline=BASE, suffix='_birch')
        (folder/(args.key+'_sweep.json')).write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
