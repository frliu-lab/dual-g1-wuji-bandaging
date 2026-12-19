"""Additional, matched acceptance checks against both earlier controller versions."""
import json
import sys
import numpy as np
from axis_check import profile, verify as check_axial, read
from feather_drag import drag
from feather_self import check as check_fingers, run as audit_fingers
from nip_release import load_pair, folder, require
from winding_support import TransferSupport

def improves(old, recent, current):
    gates = dict(
        left_index=current['path_by_pad_mm'][4] < min(old['path_by_pad_mm'][4], .90*recent['path_by_pad_mm'][4]),
        sum_path=current['axial_path_mm'] < recent['axial_path_mm'],
        minimum=current['min_N'] >= max(.095,old['min_N'],recent['min_N']),
        lower_tail=current['p01_N'] > recent['p01_N'],
        light_contact=current['drag']['weak_path_mm'] < recent['drag']['weak_path_mm'],
        open_contact=current['drag']['open_path_mm'] < recent['drag']['open_path_mm'],
        overlap=current['min_high_load_ms'] >= 180,
        observed=current['min_receiver_N']>=2. and current['min_direct_N']>=2.,
    )
    for side in ('left','right'):
        a, b = recent['motion'][side], current['motion'][side]
        gates[side+'_smooth'] = all(b[k] <= a[k]*factor for k,factor in
            [('worst_40ms_deg',1.02),('rms_accel_rad_s2',1.05),('rms_jerk_rad_s3',1.05)])
    return gates

def supplement(name, row, data):
    with np.load(folder/(name+'.npz')) as z:
        row['drag'] = drag(z)
        place=slice(11950,12300)
        axis=z['axis'][place]
        tilt=np.degrees(np.arccos(np.clip(axis[:,2],-1,1)))
        normal=z['fn'][place,3:]
        data[name+'_tilt_deg']=tilt
        data[name+'_tripod_N']=normal
        rack=z['rack'][place]
        data[name+'_rack_N']=rack
        touch=np.flatnonzero(rack>.01)
        off=np.flatnonzero(normal.sum(axis=1)==0.)
        require(len(touch)>0 and len(off)>0 and np.isfinite(rack).all(),'placement log')
        row['table']=dict(first_reaction_s=float((11950+touch[0])/500),first_off_s=float((11950+off[0])/500),
            no_support_samples=int(np.sum(rack[off]<=.001)),tilt_at_unload_deg=float(tilt[90]),
            force_at_24p16_N=normal[130].tolist(),
            thumb_after_24p22_N=float(normal[160:,0].max()),
            peak_speed_after_24p08_mm_s=float(np.linalg.norm(z['vel'][12040:12300],axis=1).max()*1000))
        sl = slice(2800,6780)
        data[name+'_grip'] = z['grip'][sl,1]
        data[name+'_factor'] = z['factor'][sl,4,0]
        f=z['force_stats']
        parts=np.split(np.arange(len(f)),np.searchsorted(f[:,0],[7,9,11,12.25]))
        row['minima_N']=[float(f[p,1].min()) for p in parts]
        row['left_index_intervals_mm']=[float(data[name+'_path'][p,4].sum()) for p in parts]
        row['below_100mN_ms']=float((f[:,1]<.10).sum()*1000*z['dt'])

def verify(key):
    axial=check_axial(key)
    load_pair('calm1')
    baseline=read('calm1_axial')
    require(baseline['passed'] and baseline['case']=='calm1','baseline')
    def mechanics(config):
        return {k:v for k,v in config.items() if k not in TransferSupport.names}
    require(mechanics(baseline['config'])==mechanics(axial['config']),'changed physics or reference')
    report=dict(case=key,baseline='calm1',previous='braid3',config=axial['config'],
                bins_s=[5.6,7,9,11,12.25,13.56],pairs=[],passed=True)
    bundle={}
    for j,suffix in enumerate(('', 'Half')):
        pair=axial['pairs'][j]
        old=pair['before']
        a=profile('calm1'+suffix,bundle)
        b=profile(key+suffix,bundle)
        require(a['sha256']==baseline['pairs'][j]['after']['sha256'] and
                b['sha256']==pair['after']['sha256'],'mismatched runs')
        supplement('calm1'+suffix,a,bundle)
        supplement(key+suffix,b,bundle)
        if not (folder/(key+suffix+'_self.json')).is_file():
            audit_fingers(key+suffix)
        b['hand_hull_mm']=check_fingers(key+suffix,b['sha256'])
        gates=improves(old,a,b)
        gates['self_500hz']=True
        place=b['table']
        gates['table_support']=place['first_reaction_s']<place['first_off_s'] and place['no_support_samples']==0
        gates['all_axial']=all(pair['gates'].values())
        report['pairs'].append(dict(dt_ms=pair['dt_ms'],before=a,after=b,gates=gates))
        report['passed'] &= all(gates.values())
        print(key+suffix,'left mm',b['path_by_pad_mm'][4],'min N',b['min_N'],
              'failed',[k for k,v in gates.items() if not v])
    (folder/(key+'_feather.json')).write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    require(report['passed'],'handoff slip, drag and tension')
    np.savez_compressed(folder/(key+'_paired.npz'),**bundle)
    from feather_evidence import check
    check(key)
    return report

if __name__=='__main__': verify(sys.argv[1])

