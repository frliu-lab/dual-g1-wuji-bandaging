from grip import *
def fit(src,hist,dest,iters=16):
    init=np.load(folder/(src+'.npz'))['q']
    z=np.load(folder/(hist+'.npz'))
    history=(z['q'][::20]-init,z['x'][::20],z['axis'][::20])
    qs=init.copy()
    for it in range(iters):
        qs=improve(qs,it+5 if src=='hold' else 16+it,1,history)
        if it%4==3 or it==iters-1:
            print(it,end=' ')
            points=report(qs)
            np.savez(folder/(dest+'.npz'),q=qs,points=points)
if __name__=='__main__':
    # Optional local experiment on a copy. Always revalidate a new fit.
    fit('precise','nominal','experimental',8)

