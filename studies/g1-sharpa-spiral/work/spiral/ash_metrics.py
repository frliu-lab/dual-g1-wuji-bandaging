"""Left-hand impulse proxies computed on two separate clocks. SI units."""
import numpy as np

WINDOWS = ((6.40,6.60),(10.40,10.60))
BASE = 'elmd0'


def events(raw,hz):
    if (hz not in (500,2000,4000) or raw.shape!=(round(.48*hz),22)
            or not np.isfinite(raw).all()):
        raise ValueError('invalid hand-back recording')
    result=[]
    for q,(a,b) in zip(np.split(raw,2),WINDOWS,strict=True):
        # Never difference across the four-second gap.
        j=np.diff(q,n=3,axis=0)*float(hz)**3
        t=a-.02+(np.arange(len(j))+1.5)/hz
        keep=(t>=a)&(t<b)
        x=j[keep]
        if x.shape!=(hz//5,22):
            raise ValueError('incorrect centered sample count')
        i,k=np.unravel_index(np.abs(x).argmax(),x.shape)
        result.append(dict(start_s=a,end_s=b,peak=float(abs(x[i,k])),
                           joint=int(36+k),peak_s=float(t[keep][i]),
                           rms=float(np.sqrt(np.mean(x*x)))))
    return result


def paired(raw,hz):
    if hz not in (2000,4000):
        raise ValueError('need native integration grid')
    return dict(native=events(raw,hz),common=events(raw[::hz//500],500))


def extract(q):
    if q.shape!=(16001,22):
        raise ValueError('incomplete 500 Hz reference')
    return np.concatenate((q[3190:3310],q[5190:5310]))


def verify_common(raw,hz,q):
    np.testing.assert_array_equal(raw[::hz//500],extract(q))
    return paired(raw,hz)
