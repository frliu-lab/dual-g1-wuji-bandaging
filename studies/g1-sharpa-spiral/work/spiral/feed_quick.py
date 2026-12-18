from feed_replay import replay
import sys,json,numpy as np
import feed_test
def run(key,params):
 mod=params.pop("module","feedcloth")
 args=[params.pop(k,v) for k,v in zip(['zone','pinky','vratio','base_k'],[.018,.0017,1.,5.])]
 weave=[params.pop(k,v) for k,v in zip(['across','diagonal','along','toe','buckle'],[1.,1.,1.,.18,1.])]
 th=[params.pop(k,v) for k,v in zip(['thumb','tp_l','thumb_r','tp_r','edge_k','edge_pad'],[0.,.002,0.,.002,0.,.002])]
 support=[params.pop(k,v) for k,v in zip(['mid_k','mid_pad','dist_k','dist_pad'],[0.,.002,0.,.002])]
 z=replay(configure=lambda m:(m.lib.support(*support),m.lib.reinforcement(*th),m.lib.blend(*args),m.lib.weave(*weave)),module=mod,end=14.8,**params)
 print(key,'tension',np.round([z['tension_low'],z['tension_high'],z['peak_norm'],z['peak_t']],3),flush=True)
 feed_test.check(key,z)
if __name__=='__main__':run(sys.argv[1],json.loads(sys.argv[2]))

