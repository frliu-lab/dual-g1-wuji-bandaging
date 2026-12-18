from hands import *
def reach(s):
    base=np.load(work/'left.npz')['bridge'][-1]
    X=reels[-1]+shift
    rest=s[0].copy()
    physical(base,X,axis);a=tips()[0].copy()
    physical(rest,X,axis);b=tips()[0].copy()
    q=base.copy()
    route=[base.copy()]
    for i in range(1,66):
        u=smooth5(i/65)
        cen=linepath(i,[0,16,32,46,65],[a.mean(0),[.401,-.167,1.128],[.230,-.201,1.088],[.221,-.210,.927],b.mean(0)])
        prior=base*(1-u)+u*rest
        goal=cen+(1-u)*(a-a.mean(0))+u*(b-b.mean(0))
        stepik(q,goal,False,prior,X,axis,9,.006+.1*smooth5((i-50)/15))
        route.append(q.copy())
    route=np.array(route)
    print(abs(route[-1]-rest).max())
    route[-1]=rest
    issue(route)
    return route
def main():
    s=np.load(work/'handle.npz')['q']
    route=reach(s)
    for k in range(147,len(s)):
        f=(k-24)/25
        old=CubicSpline(np.arange(103),s[:103])(np.clip(24+(6.71-f)*25,0,102))
        u=smooth5((k-147)/20)
        q=s[k]*(1-u)+old*u
        fit(q,f,q.copy(),7)
        s[k]=q
    evaluate(s)
    np.savez(work/'route.npz',q=s,reach=route)
if __name__=='__main__':main()

