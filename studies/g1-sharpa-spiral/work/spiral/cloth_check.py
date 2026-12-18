from coupled import *
from fabric import basis
from scipy.spatial import cKDTree
import hashlib
cases={'wrap3':{},'checkA':{'dt':.00025},'checkB':{'probe':.1},'probeHalf':{'dt':.00025,'probe':.1},'checkC':{'probe':.1,'untack':True},
       'plain':{'probe':.1,'hem':.34,'tab':1.,'twist':0.},'plainRest':{'hem':.34,'tab':1.,'twist':0.}}
def compute(z):
    cut=int(z['seam'])
    fn=z['fn']
    both=fn.min(1)>.8
    overlap=[[round(float(z['t'][a]),3),round(float(z['t'][b-1]),3)] for a,b in np.flatnonzero(np.diff(np.r_[False,both,False])).reshape(-1,2) if b-a>4]
    last=z['t'][np.flatnonzero(fn.max(1)>0)[-1]]
    release=int(np.floor(last*100))+1
    pts=z['web'][release:,:cut+1].astype(float)
    local=(pts-center)@basis
    radial_mm=np.linalg.norm(local[:,:,:,[0,2]],axis=-1)*1000
    angle=np.unwrap(np.arctan2(local[-1,:,:,0],local[-1,:,:,2]),axis=0)
    turns=(angle[-1]-angle[42])/(2*np.pi)
    centre_err=np.linalg.norm(z['x'][:3981]-CubicSpline(T,reels)(ease(z['t'][:3981]*25)),axis=1)*1000
    joint_range=float(max((lo-z['q']).max(),(z['q']-hi).max(),0))
    motion=np.linalg.norm(pts-pts[0],axis=-1)
    # Independent 100 Hz FK check against retained textile, including withdrawal.
    pad_gap=np.inf
    for k in range(796,len(z['web'])):
        d.qpos[qidx]=z['q'][k*5]
        mj.mj_kinematics(m,d)
        b=bodies.ravel()
        pos=d.xpos[b]+np.einsum('ijk,ik->ij',d.xmat[b].reshape(-1,3,3),m.geom_pos[padids.ravel()])
        tree=cKDTree(z['web'][k,:cut+1].reshape(-1,3))
        pad_gap=min(pad_gap,tree.query(pos)[0].min()*1000-9.5)
    stats={k:float(z[k]) for k in ('finish','hem','twist','soft_k','extra','tab','dt','mass','mu','brake','bend','inertia','adhesion','probe','min_pinch','max_loaded_axial_mm','max_load','tension_low','tension_high')}
    stats.update(post_cut_pad_to_node_clearance_mm=float(pad_gap),
        untack=bool(z['untack']),rigid_checks=int(z['checked_steps']),forbidden_pairs=int(z['bad_pairs']),joint_limit_excess_rad=joint_range,
        end_edge_bonds_min=int((z['bonds'][release:,cut]>=0).sum(1).min()),
        residual_motion_mm=float(motion[-1].max()*1000),
        max_motion_last_500ms_mm=float(motion[-51:].max()*1000),
        minimum_turns_across_width=float(turns.min()),midline_turns=float(turns[5]),t_end_s=float(z['t'][-1]),
        advance_mm=float(1000*(local[-1,42,5,1]-local[-1,-1,5,1])),handoff_s=overlap,
        min_overlap_ms=min(round((b-a)*1000) for a,b in overlap),max_roll_tracking_mm=float(centre_err.max()),
        last_grip_s=float(last),no_grip_s=float(z['t'][-1]-last),seam_row=cut,final_nodes=len(pts[-1].reshape(-1,3)),
        maximum_node_motion_after_release_mm=float(motion.max()*1000),
        maximum_centerline_height_above_arm_mm=float(radial_mm.max()-46),
        final_maximum_height_above_arm_mm=float(radial_mm[-1].max()-46),
        final_interlayer_bonds=int((z['bonds'][-1,:cut+1]>=0).sum()),
        final_arm_reaction_sum_N=float(z['diag'][-1,3]),final_roll_support_N=float(z['rack'][-1,-1]))
    stats['pass']=bool(stats['rigid_checks']==round(11.41/stats['dt'])+1 and not stats['forbidden_pairs'] and
        joint_range==0 and stats['t_end_s']==11.16 and len(overlap)==4 and stats['min_overlap_ms']>80 and
        stats['max_loaded_axial_mm']<5 and stats['max_roll_tracking_mm']<5 and stats['min_pinch']>1 and
        stats['tension_low']>0 and stats['tension_high']<1.5 and stats['minimum_turns_across_width']>=2 and
        stats['no_grip_s']>=2 and stats['maximum_centerline_height_above_arm_mm']<4 and pad_gap>10 and
        stats['maximum_node_motion_after_release_mm']<1 and stats['final_roll_support_N']>.15 and
        np.max(np.abs(z['diag'][796:,:3]))<1e-10)
    return stats
def main():
    result={}
    for name,params in cases.items():
        if '--rerun' in sys.argv:
            opts=dict(file='curl',bend=.15,inertia=.52,brake=.25,mu=.9,inspect=True)
            opts.update(params)
            simulate(save=name,**opts)
        result[name]=compute(dict(np.load(folder/(name+'.npz'))))
        print(name,result[name]['pass'],result[name]['maximum_node_motion_after_release_mm'])
    a=np.load(folder/'wrap3.npz');b=np.load(folder/'checkA.npz')
    result['halfstep_max_roll_delta_mm']=float(np.max(np.linalg.norm(a['x']-b['x'],axis=1))*1000)
    result['nominal_sha256']=hashlib.sha256((folder/'wrap3.npz').read_bytes()).hexdigest()
    result['pass']=result['wrap3']['pass'] and result['checkA']['pass'] and result['halfstep_max_roll_delta_mm']<.5
    result['probe_pass']=result['checkB']['pass'] and result['probeHalf']['pass']
    for name,overrides in cases.items():
        for key in ('finish','hem','twist','soft_k','extra','tab','dt','mass','mu','brake','bend','inertia','adhesion','probe','untack'):
            assert result[name][key]==overrides.get(key,result['wrap3'][key]),(name,key)
    with np.load(folder/'checkB.npz') as probe:
        assert np.array_equal(a['web'][:940],probe['web'][:940])
    (folder/'results.json').write_text(json.dumps(result,indent=2))
    assert result['pass']
if __name__=='__main__':main()

