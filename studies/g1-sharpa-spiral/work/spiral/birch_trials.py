"""Reproduce the screens and run all collision checks on each complete clock."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import re

from axis_release import job
from nip_release import folder


def check_one(case):
    def read(part):
        return json.loads((folder / f'{case}_{part}.json').read_text())
    job('nip_validate', case, 'task')
    info = read('audit')
    if not info['pass'] or not all(info['gates'].values()):
        raise ValueError(f'{case} failed task validation')

    def surfaces():
        job('nip_all', case)
        if not all(read(part)['clear'] for part in ('left','right','left_thumb')):
            raise ValueError(f'{case} failed surface test')
        if read('hub')['full']['over_0p01mm']:
            raise ValueError(f'{case} failed hub test')
        job('feather_self', case)

    def clearance():
        for module in ['settle_gap','reserve_gap','bower_surface']:
            job(module, case)

    with ThreadPoolExecutor(max_workers=7) as pool:
        jobs = [pool.submit(surfaces), pool.submit(clearance)]
        jobs += [pool.submit(job, m, case) for m in ('axis_mesh','settle_palm','fir_shell')]
        jobs += [pool.submit(job, 'nip_validate', case, part) for part in ('hands','web')]
        for task in jobs:
            task.result()
    for part in ['left','right','left_thumb','web','hands','dense','hub','self','palm','gap',
                 'reservegap','cmc','shell']:
        data = read(part)
        if data.get('sha256', info['sha256']) != info['sha256']:
            raise ValueError(f'{case} inconsistent {part} log')
    if not read('hands')['hand_clear'] or max(read('web')['penetration_mm']) or not read('dense')['clear']:
        raise ValueError(f'{case} failed mesh test')
    print(case, 'full mesh checks complete', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('keys', nargs='+')
    parser.add_argument('--grid',choices=['both','coarse','fine'],default='both')
    parser.add_argument('--jobs',type=int,default=2)
    parser.add_argument('--audit-only',action='store_true')
    args = parser.parse_args()
    cases=json.loads(Path(__file__).with_name('nip_cases.json').read_text())
    if len(set(args.keys)) != len(args.keys) or not all(
            re.fullmatch('[a-z0-9]+',key) and key in cases for key in args.keys):
        parser.error('use distinct valid cases')
    if not args.audit_only:
        job('willow_trials', *args.keys, '--grid',args.grid,'--jobs',str(args.jobs))
    for key in args.keys:
        for grid,suffix in [('coarse',''),('fine','Half')]:
            if args.grid in ('both',grid):
                check_one(key+suffix)
