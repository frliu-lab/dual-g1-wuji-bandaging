from ribbon import *
from scipy.interpolate import CubicSpline
import sys
def audit(src,save=False):
    data=dict(np.load(out/(src+'.npz')))
    qs=data['q']
    grid=np.arange(1593)/8
    interp=CubicSpline(np.arange(200),qs)
    angles=CubicSpline(np.arange(200),phase)(grid)
    q_interp=interp(grid)
    gaps=[];opp=[];bad=[]
    for j,(q,theta) in enumerate(zip(q_interp,angles)):
        pos=center+axis*(.035-.031*(theta-phase[0])/(2*np.pi))+orbit*radial(theta)
        update(q,pos)
        cs=[(-1000*c.dist,[m.geom(g).name or m.body(m.geom_bodyid[g]).name for g in c.geom]) for c in d.contact if collision(c) and c.dist<0.]
        if cs:bad.append((grid[j],max(cs)))
        gg=[];oo=[]
        for i in range(2):
            pts=np.zeros(6);ns=[];ds=[]
            for g in tip[i][:2]:
                dist=mj.mj_geomDistance(m,d,g,roll,.5,pts)
                ns.append((pts[:3]-pts[3:])/max(1e-10,dist))
                ds.append(dist*1000)
            gg.append(max(ds))
            oo.append(np.arccos(np.clip(ns[0]@ns[1],-1,1))*180/np.pi)
        gaps.append(gg);opp.append(oo)
    gaps=np.array(gaps)
    mins=gaps.min(axis=1)
    opp=np.array(opp)
    good=np.max(np.where(gaps<2,opp,0),axis=1)
    stats=dict(frames=200,fps=25,seconds=8,check_hz=200,check_samples=len(grid),scope='MuJoCo enabled pairs involving the two upper limbs including hand self collisions, roll, ribbon span and arm proxy. Cubic joint and phase interpolation. Geometric proximity only.',
        human_landmark_frames_right_left=data['confidence'].sum(axis=1).astype(int).tolist(),
        collision_samples=len(bad),max_overlap_mm=float(max((x[1][0] for x in bad),default=0)),joint_limit_violation_rad=float(max(0,(q_interp-hi).max(),(lo-q_interp).max())),
        max_speed_rad_s=float(abs(interp(grid,1)).max()*25),max_acceleration_rad_s2=float(abs(interp(grid,2)).max()*625),
        max_best_hand_thumb_index_gap_mm=float(mins.max()),p95_best_hand_thumb_index_gap_mm=float(np.percentile(mins,95)),
        min_normal_angle_deg_within_2mm=float(good.min()),median_normal_angle_deg_within_2mm=float(np.median(good)),handoff_intervals_s=[])
    both=gaps.max(axis=1)<2
    for i,j in np.flatnonzero(np.diff(np.r_[False,both,False])).reshape(-1,2):
        stats['handoff_intervals_s'].append([float(i/200),float((j-1)/200)])
    print(src,stats)
    if bad:print('worst',max(bad,key=lambda x:x[1][0]))
    if save:
        if bad or stats['joint_limit_violation_rad'] or stats['max_best_hand_thumb_index_gap_mm']>=1.5:
            raise ValueError('Candidate did not pass kinematic checks')
        data.update(time_s=np.arange(200)/25,check_time_s=grid/25,pinch_gap_mm=gaps,normal_angle_deg=opp)
        np.savez(out/'G1_Sharpa.npz',**data)
        assert np.array_equal(np.load(out/'G1_Sharpa.npz')['q'],qs)
        (out/'metrics.json').write_text(json.dumps(stats,indent=2))
    return stats
if __name__=='__main__':audit(sys.argv[1],'--save' in sys.argv)

