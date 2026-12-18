from shear_contact import *
def tune():
    p=dict(np.load(work/'safer.npz'))
    for k,q in enumerate(p['q']):
        x=(k-24)/25
        if x<2.25 or x>4.46:continue
        scale=smooth5((min(x,6.71-x)-2.25)/.68)
        physical(q,reels[-1]+shift,axis)
        des=tips()[0].copy()+scale*Bcut@np.array([-.00175,0.,-.0022])
        prior=q.copy()
        stepik(q,des,False,prior,reels[-1]+shift,axis,7,.00019)
    np.savez(work/'manual_grip.npz',**p)
if __name__=='__main__':tune()

