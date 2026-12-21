"""Independent check of pad travel while the old fourth-transfer slip was active."""
import hashlib
import json
import sys
import numpy as np
from juniper_evidence import BASE, ROOT, read, require


# Include the last point so the 11.958 to 11.980 s excursion is measurable.
FIRST, STOP = 5979, 5991


def measure(row):
    f, a, h = np.array([row[k] for k in ('normal_N','axial_N','position_mm')],float)
    require(len(h)==STOP-FIRST and np.isfinite([f,a,h]).all() and np.all(f>0.)
            and np.isfinite(row['mu']) and row['mu']>0., 'incomplete middle contact')
    utilization = np.abs(a)/(f*row['mu'])
    require(utilization.max()<=1.+1.e-9, 'friction cone')
    return dict(min_load_N=float(f.min()),peak_ratio=float(utilization.max()),
                at_limit=int(np.count_nonzero(utilization>=1.-1.e-8)),
                axial_range_mm=float(np.ptp(h)),
                axial_travel_mm=float(np.abs(np.diff(h)).sum()))


def support(seat,hz):
    """Assess the return to the table without decimating short loss of load."""
    require(hz in (2000,4000) and seat.shape==(round(.70*hz),4)
            and np.isfinite(seat).all() and (seat[:,1:3]>=0.).all(), 'placement trace')
    np.testing.assert_allclose(seat[:,0],23.90+np.arange(len(seat))/hz,atol=1.e-10,rtol=0.)
    touch=np.flatnonzero(seat[:,1]>.01)
    off=np.flatnonzero(seat[:,2]==0.)
    require(len(touch)>0 and len(off)>0 and touch[0]<off[0], 'unsupported release')
    return dict(hz=hz,frames=len(seat),first_touch_s=float(seat[touch[0],0]),
                first_off_s=float(seat[off[0],0]),unloaded_samples=len(off),
                unsupported=int((seat[off,1]<=.001).sum()),
                min_free_N=float(seat[off,1].min()),
                peak_upward_mm_s=1000*float(seat[off[0]:,3].max()))


def sample(name):
    p=ROOT/(name+'.npz')
    digest=hashlib.sha256(p.read_bytes()).hexdigest()
    require(read(name+'_audit')['sha256']==digest,'rollout identity')
    with np.load(p) as z:
        s=slice(FIRST,STOP)
        np.testing.assert_allclose(z['t'][s]+5.6,np.arange(FIRST,STOP)/500.,
                                   rtol=0.,atol=1.e-10)
        row=dict(sha256=digest,mu=float(z['mu']),normal_N=z['fn'][s,5].tolist(),
                 axial_N=z['ft'][s,5,0].tolist(),position_mm=(1000*z['h'][s,5]).tolist())
        if name not in (BASE,BASE+'Half'):
            seat=z['seat_history']
            hz=round(1./float(z['dt']))
            common=seat[::hz//500]
            p=slice(11950,12300)
            np.testing.assert_array_equal(common[:,1],z['rack'][p])
            np.testing.assert_array_equal(common[:,2],z['fn'][p,3:].sum(1))
            np.testing.assert_array_equal(common[:,3],z['vel'][p,2])
            row['support']=support(seat,hz)
            row['seat_sha256']=hashlib.sha256(seat.tobytes()).hexdigest()
    return dict(row,metrics=measure(row))


def check(key,data):
    require(data['baseline']==BASE and data['case']==key and key!=BASE
            and data['hz']==500 and data['time_s']==(np.arange(FIRST,STOP)/500.).tolist(),
            'trial or clock')
    for suffix in ('','Half'):
        old,new=[data['samples'][n+suffix] for n in (BASE,key)]
        require(old['mu']==new['mu'],'friction changed')
        for name,row in ((BASE,old),(key,new)):
            require(row['sha256']==read(name+suffix+'_audit')['sha256']
                    and row['metrics']==measure(row),'contact trace')
        with np.load(ROOT/(key+'_seat.npz')) as z:
            seat=z[key+suffix]
            require(hashlib.sha256(seat.tobytes()).hexdigest()==new['seat_sha256']
                    and support(seat,4000 if suffix else 2000)==new['support']
                    and new['support']['unsupported']==0, 'unsupported roll')
        print(key+suffix,old['metrics'],new['metrics'])


def run(key):
    traces={}
    for name in (key,key+'Half'):
        with np.load(ROOT/(name+'.npz')) as z:
            traces[name]=z['seat_history']
    np.savez_compressed(ROOT/(key+'_seat.npz'),**traces)
    result=dict(baseline=BASE,case=key,hz=500,time_s=(np.arange(FIRST,STOP)/500.).tolist(),
                samples={n+s:sample(n+s) for n in (BASE,key) for s in ('','Half')})
    check(key,result)
    (ROOT/(key+'_contact.json')).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    run(sys.argv[1])
