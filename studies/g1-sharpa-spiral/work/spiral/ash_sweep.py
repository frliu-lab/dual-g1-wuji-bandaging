"""Summarize screens and actual rollouts. This does not certify any motion."""
from pathlib import Path
from zipfile import is_zipfile
import json
import sys

import numpy as np
from catch_evidence import fourth
from ash_metrics import BASE,paired
from elm_evidence import ROOT,read,profile,require


def results(name, config):
    if not (ROOT/(name+'_screen.json')).is_file():
        require(not (ROOT/(name+'.npz')).exists() and not (ROOT/(name+'_early.json')).exists(),'missing screen')
        return dict(name=name, status='not run', complete_log=False)
    screen = read(name + '_screen')
    require(screen['name'] == name, 'wrong raw run')
    row = {k:screen[k] for k in ('name','dt','passed_screen','minimum','at','overlap',
                                'drift_mm','collisions','slip_mm')}
    path = ROOT/(name+'.npz')
    row['complete_log'] = is_zipfile(path)
    early=ROOT/(name+'_early.json')
    if early.is_file():
        row['early']=read(name+'_early')
    if not row['complete_log']:
        return row
    with np.load(path) as z:
        hz = round(1./float(z['dt']))
        require(hz in (2000,4000) and row['dt'] == float(z['dt']), 'dt')
        from hemlock_evidence import contact_events
        row['touchdown']=contact_events(z['release_trace'],hz)
        row['approach_gap_mm']=float(z['release_trace'][round(6.282*hz),3])
        data = profile(z['q'][:,36:58])
        stats = fourth(z['fourth_left'],hz)
        row['release']=paired(z['unload_left'],hz)
        cut = z['uncut_projection']
        row.update(complete_config=all(k in z and z[k].item()==v for k,v in config.items()),
                   left_rms=data['full'], release_rms=data['release_rms'],
                   fourth=stats,
                   before_cut_N=float(cut.min()), before_cut_time_s=13.56+int(cut.argmin())/hz,
                   end_cut_s=13.56+len(cut)/hz,
                   stops=int(z['limits_hit']), bad=int(z['bad_pairs']),
                   fourth_middle_mm=float(z['slip_log'][round(hz*6.1):round(hz*7.1),0,5].sum()))
    return row


def report(cases, keys, selected, *, baseline=BASE, suffix='_ash'):
    base = cases[baseline]
    rows = []
    for k in keys:
        require(k != baseline, 'cannot include the baseline in new trials')
        diff = {a:b for a,b in cases[k].items() if base.get(a)!=b}
        tests = [results(k+suffix,cases[k]) for suffix in ('','Half')]
        require(any('dt' in t for t in tests), 'missing trials')
        rows.append(dict(case=k, delta=diff, tests=tests))
    require(selected in keys and read(selected+suffix)['passed'], 'uncertified result')
    pick = next(row for row in rows if row['case']==selected)
    require(all(r['complete_log'] and r['complete_config'] for r in pick['tests']), 'incomplete winner')
    return dict(chosen=selected,baseline=baseline,
                meaning='13.6 s screen. Full logs use 32 s, 500 Hz left finger RMS and native precut minimum. '
                        'Not run indicates a grid skipped after its counterpart failed or was not selected for pairing. '
                        'Only the release files establish acceptance.',trials=rows)


if __name__=='__main__':
    cases=json.loads(Path(__file__).with_name('nip_cases.json').read_text())
    key=sys.argv[1]
    summary=report(cases,sys.argv[2:],key)
    (ROOT/(key+'_sweep.json')).write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
