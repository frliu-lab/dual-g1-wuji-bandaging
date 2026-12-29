"""Replay the receiving hand ablations in isolation. Never certify from a branch."""
import argparse
import numpy as np
from occl_plan import config,OUT,FEED,savejson,sha
from occl_window import Window


def study(key,hz):
    ctl=Window(config(key),hz)
    cfg=config(key)
    previous=config('ors1')
    # These terms start after the snapshot. Earlier trajectory and initial
    # state are identical. The paired trial always runs with fresh dynamics.
    layer=('seat_follow','seat_opposition','late_middle','late_thumb',
           'cushion_lead_ms','cushion_speed','index_yield')
    ablations={'selected':{}, 'without_thumb_cushion':{'cushion_speed':0.},
        'without_index_yield':{'index_yield':0.},
        'without_velocity_preview':{'approach_predict_ms':0.},
        'initial_controller':{k:previous.get(k,0.) for k in layer}}
    scores={k:ctl.eval(v,7.103) for k,v in ablations.items()}
    repeat=ctl.eval({},7.103)
    assert repeat==scores['selected']
    raw=FEED/(key+('Half' if hz==4000 else '')+'.npz')
    import time
    deadline=time.time()+300.
    while not (OUT/(raw.stem+'_run.json')).exists():
        if time.time()>deadline:raise TimeoutError('full simulation missing')
        time.sleep(3.)
    with np.load(raw) as full:
        expected=full['fourth_left']
        actual=np.asarray(ctl.state['fourth_left'])
        np.testing.assert_array_equal(actual,expected[:len(actual)])
    for label,data in scores.items():
        data['continuous_index']=bool(data['peak']<1.e8)
        if not data['continuous_index']:data['peak']=None
    savejson(OUT/(key+'_'+str(hz)+'_ablation.json'),dict(hz=hz,case=key,
        sha256=sha(raw),scope='diagnostic branches, from 11.88 to 12.703 s',
        settings={k:cfg.get(k,0.) for k in layer},overrides=ablations,
        reproduced_native_samples=len(actual),results=scores))
    print(hz,{k:d['peak'] for k,d in scores.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('key')
    p.add_argument('hz',type=int,choices=(2000,4000))
    args=p.parse_args()
    study(args.key,args.hz)
