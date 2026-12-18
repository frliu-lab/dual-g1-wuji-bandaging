from audit import *
data=dict(np.load(out/'continuous.npz'))
qs=data['q']
init=qs.copy()
for it in range(12):
    qs=improve(qs,init,10,pinch=.95,dense=2)
    np.savez(out/'candidate.npz',**dict(data,q=qs))
    st=audit("candidate")
    if not st['collision_samples'] and st['max_best_hand_thumb_index_gap_mm']<1.5 and not st['joint_limit_violation_rad']:
        audit("candidate",True)
        break
else:raise RuntimeError('trajectory requires further refinement')

