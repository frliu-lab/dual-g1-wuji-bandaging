"""Estimate free tangent sweep across the full-width roll and hand shell.
Find an exposed departure sector. The estimate never overrides simulated nodes."""
from feed_sim import *
import hand_shell
def sweep(z,j,offsets):
    d.qpos[:]=z['body_q'][j]
    mj.mj_fwdPosition(m,d)
    X=z['x'][j];A=z['axis'][j]
    k=j//5
    u=z['web'][k,z['rows'][k],5]-X;u/=np.linalg.norm(u)
    h=np.cross(A,u)
    c,d0=np.cos(np.radians(offsets)),np.sin(np.radians(offsets))
    rim=(X+.027*(c[:,None]*u+d0[:,None]*h))
    r=rim-center
    da=r@axis
    length=np.linalg.norm(r-da[:,None]*axis,axis=1)
    a0=np.arctan2(r@front,r@up)-np.arccos(.047/length)
    end=center+.047*(np.sin(a0[:,None])*front+np.cos(a0[:,None])*up)+da[:,None]*axis
    tangent=unit(end-rim)
    n=unit(np.cross(tangent,A))
    # Kept conservative for the feed zone where the sheet can reach hands.
    minimum=np.full((len(offsets),2),.010)
    label=np.full((len(offsets),2),'',dtype=object)
    for piece in hand_shell.parts(m):
        i=int(piece.name.startswith('left'))
        if not piece.name.startswith(('left','right')):continue
        b=piece.body;rot=d.xmat[b].reshape(3,3);p=d.xpos[b]+rot@piece.offset
        if abs((p-X)@A)>piece.radius+.064:continue
        rel=p-rim
        side=dot(rel,n)
        L=dot(rel,tangent)
        mask=(abs(side)<piece.radius+.012)&(L>-piece.radius-.01)&(L<.074+piece.radius)
        if not mask.any():continue
        vertices=piece.v@rot.T+p
        # Take the crossing depth between the two envelopes.
        for idx in np.flatnonzero(mask):
            distal=vertices-rim[idx]
            tt=distal@tangent[idx]
            use=(tt>=0)&(tt<.075)&(abs(distal@A)<.059)
            if not use.any():continue
            signed=distal[use]@n[idx]
            margin=max(signed.min(),-signed.max())
            if margin<minimum[idx,i]:
                minimum[idx,i]=margin
                label[idx,i]=piece.name
    return minimum,label
if __name__=='__main__':
    z=dict(np.load(out/'dex'/'pick7.npz'))
    a=np.arange(-20,111,5)
    rows=[]
    for j in range(2800,7001,20):
        g,L=sweep(z,j,a)
        rows.append(g)
        if j%60==0:
            ok=a[g.min(1)>.0003]
            print('%.2f'%(j/500),ok if len(ok) else 'blocked',end=' ')
            print(' '.join('%s%.1f'%(L[i,gt.argmin()],gt.min()*1e3) for i,gt in enumerate(g) if i in (4,13)))
    np.savez(work/'sector.npz',g=rows,a=a)
    G=np.array(rows).min(2)
    print('best',[(a[i],int(c)) for i,c in enumerate((G<=0).sum(0))])

