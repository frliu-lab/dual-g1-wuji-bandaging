"""Compare finger comfort, transfer and force against the frozen reference."""
import math
from pathlib import Path
import numpy as np
from relay_plan import FEED,OUT,BASE,savejson
from catch_evidence import fourth


def onset(trace,hz):
    if trace.shape!=(round(7.96*hz),6) or not np.isfinite(trace).all():
        raise ValueError('invalid contact trace')
    force=trace[:,1]
    start,stop=round(6.10*hz),round(7.10*hz)
    i=start+int(np.argmax(force[start:stop]>0.))
    if force[start-1]!=0 or i+hz//50>stop or (force[i:stop]<=0.).any():
        raise ValueError('interrupted left index')
    return dict(index_first_N=float(force[i]),first_time_s=5.6+i/hz,
                index_impulse_10_20_mNs=[math.fsum(force[i:i+ms*hz//1000])*1000/hz for ms in (10,20)])


def direct(z,hz):
    return dict(fourth_left_jerk=fourth(z['fourth_left'],hz),
                fourth_left_contact=onset(z['release_trace'],hz))


def judge(checks):
    report=[]
    for c in checks:
        a,b=(c['measured'][label] for label in ('baseline','retarget'))
        ratio=np.array(b['jerk_rms_rad_s3_RL'])/a['jerk_rms_rad_s3_RL']
        peak=b['fourth_left_jerk']['peak']/a['fourth_left_jerk']['peak']
        flags=dict(jerk_within_five_pct=bool(np.max(ratio)<=1.05),
                   fourth_peak_held=bool(peak<=1.05),
                   sustained_load=bool(b['tension_min_max_N'][0]>=.08 and b['uncut_min_N']>=.035),
                   full_slip_below_five=bool(max(b['slip_mm_RL_tripods'])<5.),
                   positive_tension=bool(b['tension_min_max_N'][0]>0 and b['uncut_min_N']>0))
        base=a['fourth_left_contact']
        actual=b['fourth_left_contact']
        if c['hz']==4000:
            flags['reduced_index_impulses']=all(v<u for v,u in zip(
                actual['index_impulse_10_20_mNs'],base['index_impulse_10_20_mNs'],strict=True))
        flags['cut_tension_gain']=bool(b['uncut_min_N']>a['uncut_min_N'])
        flags['limited_touch_force']=bool(actual['index_first_N'] < .135)
        flags['impact_budget']=bool(b['fourth_left_jerk']['peak'] < (10840 if c['hz']==2000 else 18018))
        report.append(dict(hz=c['hz'],jerk_rms_ratio_RL=ratio.tolist(),
            fourth_left_peak_ratio=peak,checks=flags,passed=all(flags.values())))
    return report


def compare(names):
    from relay_accept import inspect_motion
    scores=[]
    for key in names:
        try:
            checks=[inspect_motion(key,fine) for fine in (False,True)]
        except ValueError as error:
            if str(error) not in ('interrupted left index','task gates','task regression'):
                raise
            scores.append(dict(key=key,eligible=False,reason=str(error)))
            print(key,'excluded',error,flush=True)
            continue
        ratings=judge(checks)
        savejson(OUT/(key+'_screen.json'),dict(run=checks,naturalness=ratings))
        def ratio(p):return round(100*(p-1.),2)
        scores.append(dict(key=key,rms_delta_pct_RL=[[ratio(v) for v in r['jerk_rms_ratio_RL']] for r in ratings],
                    fourth_peak_delta_pct=[ratio(r['fourth_left_peak_ratio']) for r in ratings],
                    min_tension_N=[c['measured']['retarget']['tension_min_max_N'][0] for c in checks],
                    min_pre_cut_N=[c['measured']['retarget']['uncut_min_N'] for c in checks],
                    free_RL_pct=[a['free_q_improvement_pct'] for a in checks[0]['transfer']],
                    full_mesh_audits_required=True,eligible=all(r['passed'] for r in ratings)))
        print(key,scores[-1]['eligible'],scores[-1]['rms_delta_pct_RL'],
            scores[-1]['fourth_peak_delta_pct'],np.round(scores[-1]['min_pre_cut_N'],5),flush=True)
    savejson(OUT/'candidates.json',scores)


if __name__=='__main__':
    import sys
    compare(sys.argv[1:])
