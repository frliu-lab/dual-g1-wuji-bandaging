"""Summarize screens and actual rollouts. This does not certify any motion."""
from pathlib import Path
from zipfile import is_zipfile
import json
import sys

import numpy as np
from catch_evidence import fourth
from elm_evidence import BASE, ROOT, read, profile, require


def results(name, config):
    screen = read(name + '_screen')
    require(screen['name'] == name, 'wrong raw run')
    row = {k:screen[k] for k in ('name','dt','passed_screen','minimum','at','overlap',
                                'drift_mm','collisions','slip_mm')}
    path = ROOT/(name+'.npz')
    row['complete_log'] = is_zipfile(path)
    if not row['complete_log']:
        return row
    with np.load(path) as z:
        hz = round(1./float(z['dt']))
        require(hz in (2000,4000) and row['dt'] == float(z['dt']), 'dt')
        data = profile(z['q'][:,36:58])
        stats = fourth(z['fourth_left'],hz)
        cut = z['uncut_projection']
        row.update(complete_config=all(k in z and z[k].item()==v for k,v in config.items()),
                   left_rms=data['full'], release_rms=data['release_rms'],
                   fourth=stats,
                   before_cut_N=float(cut.min()), before_cut_time_s=13.56+int(cut.argmin())/hz,
                   end_cut_s=13.56+len(cut)/hz,
                   stops=int(z['limits_hit']), bad=int(z['bad_pairs']),
                   fourth_middle_mm=float(z['slip_log'][round(hz*6.1):round(hz*7.1),0,5].sum()))
    return row


def report(cases, keys, selected):
    base = cases[BASE]
    rows = []
    for k in keys:
        require(k != BASE, 'cannot include the baseline in new trials')
        diff = {a:b for a,b in cases[k].items() if base.get(a)!=b}
        tests = [results(k+suffix,cases[k]) for suffix in ('','Half')]
        rows.append(dict(case=k, delta=diff, tests=tests))
    require(selected in keys and read(selected+'_elm')['passed'], 'uncertified result')
    pick = next(row for row in rows if row['case']==selected)
    require(all(r['complete_log'] and r['complete_config'] for r in pick['tests']), 'incomplete winner')
    return dict(chosen=selected,baseline=BASE,
                meaning='13.6 s screen. Full logs use 32 s, 500 Hz left finger RMS and native precut minimum. '
                        'Exploratory logs lacking the new exported control gains cannot qualify. '
                        'Only the release files establish acceptance.',trials=rows)


if __name__=='__main__':
    cases=json.loads(Path(__file__).with_name('nip_cases.json').read_text())
    key=sys.argv[1]
    summary=report(cases,sys.argv[2:],key)
    (ROOT/(key+'_sweep.json')).write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
