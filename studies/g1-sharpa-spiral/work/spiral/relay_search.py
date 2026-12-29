"""Screen receiving-pad motions, then verify one measured-gap gain schedule on both clocks."""
from relay_grid import *
from concurrent.futures import ThreadPoolExecutor
from relay_servo import KEYS,parse
from occl_approach import approach_gap


def paths(k,h):
    return OUT/'probe'/f'{k}_{h}'


def rows(k,h,id):
    p=paths(k,h)
    req=p/('input'+id+'.json')
    resp=p/('out'+id+'.json')
    if not resp.exists():return []
    return [(a['cfg'],r) for a,r in zip(json.loads(req.read_text()),json.loads(resp.read_text()),strict=True)]


def preview(k,h):
    return approach_gap(*json.loads((paths(k,h)/'base.json').read_text())['pre'][-2:],4.)


def score(r,h,n=4):
    if r['peak']>=1.e7:return 1.e8
    coarse=h==2000
    x=max(r['stages'][:n])/(9077 if coarse else 14291)
    y=r['early']/(.65 if coarse else .85)
    z=r['impulse']/(2.85 if coarse else 3.1)
    return max(x,y,z)+.12*x+.12*y+.14*z


def best(k,h,ids,n=4,limit=3):
    pool=[row for i in ids for row in rows(k,h,i) if row[1]['peak']<1.e7]
    return sorted(pool,key=lambda pair:score(pair[1],h,n))[:limit]


def see(k,h,ids,n=4,limit=3):
    for c,r in best(k,h,ids,n,limit):
        print(k,h,np.round([c.get(a,0.) for a in KEYS],5),
            np.round(r['stages']).astype(int),np.round([r['force'],r['early'],r['impulse']],4),flush=True)


def schedule(k,settings):
    (a,x),(b,y)=sorted([(preview(k,h),p) for h,p in settings.items()])
    if b-a<.011:raise ValueError('insufficient velocity separation')
    # Low/high gap envelopes have a finite transition, rather than a mode switch.
    center=round(.5*(a+b),4)
    width=min(.03,max(.0104,.64*(b-a)))
    coeff=[center-.5*width,center+.5*width]+[params.get(key,0.) for params in (x,y) for key in KEYS]
    raw=','.join(format(v,'.10g') for v in coeff)
    parse(raw)
    return raw


def stage1(k,h):
    opts=[dict(relief=float(x),yielding=float(y)) for x in np.arange(-.08,.081,.02) for y in np.arange(-.03,.091,.02)]
    return probe(k,h,'v1',opts,6.326)


def stage2(k,h):
    start=best(k,h,['v1'],1,4)
    opts=[dict(p,middle=m) for p,r in start for m in np.linspace(-.07,.13,15)]
    if opts:return probe(k,h,'v2',opts,6.337)


def stage3(k,h):
    start=best(k,h,['v2'],2,3)
    opts=[dict(p,opposition=u) for p,r in start for u in np.linspace(-.04,.04,9)]
    if opts:return probe(k,h,'v3',opts,6.414)


if __name__=='__main__':
    import sys
    fn={'v1':stage1,'v2':stage2,'v3':stage3}[sys.argv[1]]
    with ThreadPoolExecutor(10) as pool:
        list(pool.map(lambda item:fn(*item),[(k,h) for k in sys.argv[2:] for h in (2000,4000)]))
