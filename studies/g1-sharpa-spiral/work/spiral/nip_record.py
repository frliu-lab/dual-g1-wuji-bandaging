"""Cross-check numerical, hand and web evidence. No synchronization video export."""
from pathlib import Path
import numpy as np
import json
import sys
import hashlib
from nip_sim import work
from nip_validate import write,read
from feed_cylinder import measure

def summary(key):
    a=read(key+'_audit')
    h=read(key+'_hands')
    w=read(key+'_web')
    thumb=read(key+'_left_thumb')
    p=work/(key+'.npz')
    digest=hashlib.sha256(p.read_bytes()).hexdigest()
    assert all(q['sha256']==digest for q in [a,h,w,thumb])
    full_mesh={}
    for side in ('left','right'):
        name=key+'_'+side
        if not (work/(name+'.json')).is_file():continue
        mesh=read(name)
        assert mesh['sha256']==digest and mesh['samples']==3201 and mesh['hz']==100
        assert not mesh['left_thumb_only']
        full_mesh[side]=dict(samples=mesh['samples'],crossings=mesh['intersecting_samples'],
            affected_links={link:len(events) for link,events in mesh['crossings_by_link'].items() if events})
    dep=np.array(w['penetration_mm'])
    assert a['time_s']==32 and thumb['samples']==3201 and len(dep)==800
    with np.load(p) as z:
        online=float(z['max_loaded_axial_mm'])
        stats=z['force_stats']
        # During initial pressing and after severing, the signed resultant
        # includes compression of the roll and recoil of its free remnant.
        # Keep this diagnostic distinct from the winding load measurement.
        projected=z['tension']
        first_cut=int(np.flatnonzero(z['logkey'][:,2]==11)[0])
        def scope(a,b):
            f=projected[a:b]
            return dict(hz=500,begin_s=a/500.,end_exclusive_s=b/500.,
                        samples=len(f),min_N=float(f.min()),max_N=float(f.max()),
                        negative=int(np.count_nonzero(f<0)))
        signed=dict(initial_and_press=scope(0,2800),wind_to_cut=scope(2800,first_cut),
                    after_cut=scope(first_cut,len(projected)))
        nonpositive=int(np.sum(stats[:,1]<=0))
        low=dict(nonpositive_steps=nonpositive,nonpositive_ms=float(nonpositive*z['dt']*1000),
                 lowest_elapsed_s=float(stats[stats[:,1].argmin(),0]))
        assert np.isfinite(stats).all()
        np.testing.assert_allclose([stats[:,1].min(),stats[:,1].max()],a['tension_range_N'])

        event=None
        if 'slip_event' in z:
            time,index,normal,displacement=map(float,z['slip_event'])
            assert abs(online-displacement)<.000001
            event=dict(elapsed_s=time,digit=('right_thumb','right_index','right_middle',
                       'left_thumb','left_index','left_middle')[int(index)],normal_N=normal,offset_mm=displacement)
        x=z['x'][::5]
        v=z['axis'][::5]
        rows=z['rows']
        web=z['web']
        from nip_check import measure as elements, FIELDS
        flat=measure(web,x,v,rows)
        full=elements({k:z[k] for k in FIELDS})
        surface=full['winding']
        assert full['full']['samples']==3201 and surface['samples']==796
        assert all(read(key+'_'+t)['mesh']=='nip' for t in ('left','right','left_thumb'))
        # A second diagnostic independent of the hand. Radial incursion
        # within the roll span, including its yielding outer layers.
        frame=np.arange(560,1356)
        offsets=np.arange(1,9)
        deployed=rows[frame,None]>=offsets
        d=web[frame[:,None],rows[frame,None]-offsets]-x[frame,None,None]
        dv=v[frame,None,None]
        gap=(d*dv).sum(3)
        radial=np.linalg.norm(d-dv*gap[...,None],axis=-1)
        inner=1000*np.where((abs(gap)<.059)&deployed[...,None],np.maximum(.027-radial,0.),0.)
        j,k,c=np.unravel_index(inner.argmax(),inner.shape)
        roll=dict(max_mm=float(inner.max()),elapsed_s=float(frame[j]*.01),
            row_from_peel=int(offsets[k]),column=int(c),sample_hz=100,
            samples_over_1mm=int((inner.max(axis=(1,2))>1.).sum()))
    return dict(name=key,sha256=digest,dt_ms=a['dt']*1000,checked_steps=a['checked_steps'],
        passes_numerical_gates=a['pass'],failed=[k for k,v in a['gates'].items() if not v],
        min_overlap_ms=a['min_overlap_ms'],intervals_s=a['overlaps_s'],
        peak_loaded_axial_mm=max(online,a['max_loaded_axial_deviation_mm']),
        loaded_axial_500hz_mm=a['max_loaded_axial_deviation_mm'],loaded_axial_solver_mm=online,peak_axial_event=event,
        loaded_axial_both_rates_pass=max(online,a['max_loaded_axial_deviation_mm'])<5.,max_roll_error_mm=a['roll_error_mm'],
        signed_roll_projection=signed,winding_tension_N=a['tension_range_N'],low_tension=low,peak_resultant_N=a['peak_vector_N'],
        min_turns=a['min_turns'],advance_mm=a['advance_mm'],end_bonds_before_press=a['end_bonds_before_press'],
        min_bonds_after_press=a['min_bonds_after_press'],release_s=a['release_s'],
        peak_after_release_mm=a['max_after_release_motion_mm'],rigid_pairs=a['rigid_pairs'],
        motion=h['motion'],left_thumb_intersecting_samples=thumb['intersecting_samples'],
        left_thumb_total_samples=thumb['samples'],left_thumb_rate_hz=thumb['hz'],
        visible_hand_gaps_mm=h['minimum_mm'],nonroot_finger_palm_peak_mm=h['hand']['finger_palm']['peak_mm'],
        visible_intersection_frames=int((dep>0).sum()),above_1mm_frames=int((dep>1).sum()),
        worst_frame_mm=float(dep.max()),worst_s=float(dep.argmax()/25.),affected_links=w['links'],
        straight_chord_diagnostic=flat,reel_mesh=full,roll_envelope=roll,roll_surface=surface,mesh_100hz=full_mesh,clear=h['hand_clear'] and thumb['clear'] and bool(dep.max()<=0.),
        both_hands_clear_100hz=len(full_mesh)==2 and all(m['crossings']==0 for m in full_mesh.values()))
def record(key,pair=None):
    source=key+'_pair' if (work/(key+'_pair.json')).is_file() else 'summary'
    if pair is None:pair=read(source)
    states=[summary(n) for n in [key,key+'Half']]
    assert all(pair[x['name']]['sha256']==x['sha256'] for x in states)
    result=dict(cases=states,paired_wbc_pass=pair['paired_wbc_pass'],
        max_reel_delta_mm=pair['max_roll_difference_mm'],max_tool_delta_mm=pair['max_tool_difference_mm'],
        complete=bool(pair['complete'] and all(x['clear'] and x['loaded_axial_both_rates_pass'] for x in states)),paired_hardware_tests=False)
    result['full_rate_transfer_check']=all(x['loaded_axial_both_rates_pass'] for x in states)
    result['both_hands_clear_100hz']=all(x['both_hands_clear_100hz'] for x in states)
    # A veto, not proof of continuous separation. No material-compression
    # parameter has been identified for the roll. No penetration allowance.
    result['reel_node_check']=all(x['roll_envelope']['max_mm']==0. for x in states)
    # 10 micrometres is a numerical tolerance on the single-precision
    # position logs. The maximum depth is always retained without clipping.
    result['reel_surface_check']=all(x['reel_mesh']['full']['over_0p01mm']==0 and x['roll_surface']['over_0p01mm']==0 for x in states)
    result['unbroken_tension_check']=all(x['signed_roll_projection']['wind_to_cut']['min_N']>0 and
                                       x['low_tension']['nonpositive_steps']==0 for x in states)
    result['complete'] &= result['unbroken_tension_check'] and result['reel_surface_check'] and result['reel_node_check'] and result['both_hands_clear_100hz']
    write(key+'_record',result)
    for s in states:print(key,s['dt_ms'],s['visible_intersection_frames'],s['above_1mm_frames'],s['roll_surface'])
    return result
if __name__=='__main__':record(sys.argv[1])

