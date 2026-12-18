from manual_plan import *
# Round-ended spring shears, local axes opening, reach, transverse.
Bcut=np.stack([Fend[0],axis,-Fend[2]],1)
pivot=panel([.044,-.112,.024])
jaw=.205
# fixed and moving handle contact locations in the closed tool
def handle(a,space=0.,flip=False):
    inner=np.array([.037,-.073,0.])
    inner[:2]=np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])@inner[:2]
    inner[0]-=.015+space
    h=.060+.015+space
    if flip:
        return np.array([[h,-.073,0],inner+[0,.012,0],inner-[0,.012,0]])
    return np.array([inner,[h,-.061,0],[h,-.085,0]])
def find(centre,B,flip=False,prior=None):
    q=final.copy() if prior is None else prior.copy()
    goal=centre+handle(jaw,0.,flip)@B.T
    physical(q,reels[-1]+shift,axis)
    a=tips()[0].copy()
    for x in np.linspace(.02,1,34):
        e=stepik(q,x*goal+(1-x)*a,False,final,reels[-1]+shift,axis,5,.00085)
    physical(q,reels[-1]+shift,axis)
    gaps=[(d.geom_xpos[g,2]-m.geom_rbound[g]-table,label(g)) for g in range(m.ngeom) if m.geom_contype[g] and label(g).startswith('right_') and d.geom_xpos[g,0]>.18]
    print('flip',flip,'err',round(e,1),'gap',min(gaps,default=0),'q',q[:7].round(1),'tip',np.round((tips()[0]-centre)@B*1e3).astype(int).ravel())
    return q
if __name__=='__main__':
    for flip in [False,True]:
        q=find(pivot,Bcut,flip)
        for a in [0,1.57,-1.57,3.14]:
            B=Rotation.from_rotvec([0.,0.,a]).as_matrix()
            pos=np.array([.325,-.214,table+.022])-B@np.array([.04,-.072,0])
            q=find(pos,B,flip)

