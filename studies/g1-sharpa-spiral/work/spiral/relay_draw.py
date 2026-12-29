"""Calibrate terminal take-up. A branch never replaces the paired full trials."""
import sys
import numpy as np
import json
from relay_plan import OUT,config,savejson
from relay_cut import Window


def scan(key,hz,extended=False):
    out=OUT/(key+'_'+str(hz)+('_extra.json' if extended else '_draw.json'))
    ctl=Window(config(key),hz)
    first=ctl.eval({})
    print('baseline',key,hz,first,flush=True)
    opts=[{}]
    # Both clocks use identical target motion. The table covers early
    # and late tightening, without changing cloth, friction or cutter.
    for f in (.09,.17,.25,.32):
        for u in (.58,.63,.68,.73,.78,.84,.91):
            opts.append(dict(cut_draw=u,cut_finish=f,finish_draw=.235))
    opts += [dict(cut_draw=d,cut_finish=.132,finish_draw=x)
             for d in (.612,.655,.71,.80) for x in (.14,.19,.25)]
    if extended:
        opts=[{}]+[dict(cut_draw=u,cut_finish=f,finish_draw=.235)
                   for u in (.96,1.02,1.09,1.18,1.30,1.45,1.65,1.85,2.05)
                   for f in (0.,.09,.2,.35)]
        opts+=[dict(cut_draw=u,cut_finish=.04,finish_draw=.11)
               for u in (.99,1.10,1.21,1.35,1.55)]
    records=[]
    for cfg in opts:
        try:
            data=ctl.eval(cfg)
        except RuntimeError as e:
            data=dict(integrity=False,error=str(e))
        records.append(dict(option=cfg,metrics=data))
        tmp=out.with_suffix('.tmp')
        savejson(tmp,dict(case=key,hz=hz,trials=records,complete=False))
        tmp.replace(out)
    if ctl.eval({})!=first:raise RuntimeError('snapshot drift')
    savejson(out,dict(case=key,hz=hz,trials=records,complete=True))


def scores(key,extended=False):
    def read(hz):return json.loads((OUT/(key+'_'+str(hz)+('_extra.json' if extended else '_draw.json'))).read_text())
    a,b=read(2000),read(4000)
    viable=[]
    for l,r in zip(a['trials'],b['trials']):
        if l['option']!=r['option']:raise ValueError('mixed grids')
        u,v=l['metrics'],r['metrics']
        if not (u['integrity'] and v['integrity']):continue
        x,y=u['min_N'],v['min_N']
        if x<=.049202 or y<=.03621:continue
        drift=abs(u['cut_time']-v['cut_time'])
        viable.append((min(x,y)+.2*min(x-.0492,y-.0362)-.3*drift,x,y,l['option'],drift))
    return sorted(viable,key=lambda item:-item[0])


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('case')
    p.add_argument('hz',nargs='?',type=int,choices=(2000,4000))
    p.add_argument('--extended',action='store_true')
    args=p.parse_args()
    if args.hz:scan(args.case,args.hz,args.extended)
    else:print(scores(args.case,args.extended)[:6])
