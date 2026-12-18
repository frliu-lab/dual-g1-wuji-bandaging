from touch import *
from collections import defaultdict
def contact_audit(z,stride=20):
    m.geom_margin[:]=0
    bad=defaultdict(list)
    for j in range(0,len(z['t']),stride):
        physical(z['q'][j],z['x'][j],z['axis'][j])
        for c in d.contact:
            if c.dist<0 and check(c):
                bad[tuple(label(g) for g in c.geom)].append((round(-1000*c.dist,4),float(z['t'][j])))
    for pair,vs in sorted(bad.items(),key=lambda p:-max(p[1])[0])[:22]:
        print(*pair,max(vs),vs[0][1],vs[-1][1])
    print('pairs',len(bad))
    return bad
if __name__=='__main__':
    z=np.load(folder/((sys.argv[1] if len(sys.argv)>1 else 'run')+'.npz'))
    review(z)
    contact_audit(z,int(sys.argv[2]) if len(sys.argv)>2 else 20)

