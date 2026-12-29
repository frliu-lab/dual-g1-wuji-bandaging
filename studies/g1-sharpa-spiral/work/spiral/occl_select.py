"""Rank complete 32 s simulations. Selection is not acceptance."""
import sys
import json
from pathlib import Path
from occl_plan import OUT,savejson,FEED
from occl_quality import compare


def order(keys):
    compare(keys)
    rows=json.loads((OUT/'candidates.json').read_text())
    pool=[]
    for row in rows:
        if not row['eligible']:continue
        name=row['key']
        history=json.loads((OUT/(name+'_screen.json')).read_text())['run']
        runs=[r['measured']['retarget'] for r in history]
        gains=[t['fourth_left_jerk']['peak']/r['measured']['baseline']['fourth_left_jerk']['peak']
                for t,r in zip(runs,history)]
        if any(t['fourth_left_contact']['index_first_N']>=r['measured']['baseline']['fourth_left_contact']['index_first_N']
               for t,r in zip(runs,history)):
            continue
        pool.append(dict(key=name,worst_peak_ratio=max(gains),min_cut_N=min(row['min_pre_cut_N']),
                         max_slip_mm=max(max(t['slip_mm_RL_tripods']) for t in runs),
                         max_impulse_mNs=max(t['fourth_left_contact']['index_impulse_10_20_mNs'][1] for t in runs)))
    pool.sort(key=lambda x:(round(x['worst_peak_ratio'],3),-x['min_cut_N'],x['max_slip_mm']))
    if not pool:raise ValueError('no eligible pairs')
    savejson(OUT/'ranked.json',dict(rank=pool,screen=rows,requires_full_audit=True))
    print('priority',pool[0]['key'],flush=True)


if __name__=='__main__':order(sys.argv[1:])
