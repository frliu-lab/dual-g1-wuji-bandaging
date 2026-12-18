"""Secondary diagnostics on 500 Hz logs, independent of rendering."""
from touch import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def slip(z):
    ps=[]
    for q in z['q']:
        d.qpos[qidx]=q
        mj.mj_kinematics(m,d)
        ps.append(d.xpos[bodies.ravel()]+np.einsum('ijk,ik->ij',d.xmat[bodies.ravel()].reshape(-1,3,3),m.geom_pos[padids.ravel()]))
    ps=np.array(ps)
    A=z['axis'][:,None,:]
    r=ps-z['x'][:,None,:]
    h=dot(r,A)
    N=unit(r-h[:,:,None]*A)
    U=cross(A,N)
    dt=z['t'][1]-z['t'][0]
    vr=np.gradient(ps,dt,axis=0)-z['vel'][:,None,:]-cross(z['omega'][:,None,:],h[:,:,None]*A+.027*N)-.027*z['rotor'].repeat(3,axis=1)[:,:,None]*U
    delta=np.stack([dot(vr,A),dot(vr,U)],axis=-1)*dt*1000
    peak=[]
    for g in range(6):
        intervals=np.where(np.diff(np.r_[False,z['fn'][:,g]>.8,False]))[0].reshape(-1,2)
        for a,b in intervals:
            delta_x=np.cumsum(delta[a:b,g],axis=0)
            peak.append(float(np.linalg.norm(delta_x,axis=1).max()))
    return max(peak)
if __name__=='__main__':
    results=json.loads((folder/'checks.json').read_text())
    diagnostic={name:slip(dict(np.load(folder/(name+'.npz')))) for name in ['nominal','half','light','heavy']}
    print(diagnostic)
    (folder/'pad_excursion_mm.json').write_text(json.dumps(diagnostic,indent=2))
    assert max(diagnostic.values())<5.
    z=dict(np.load(folder/'nominal.npz'))
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':'#132536','axes.labelcolor':'#132536','ytick.color':'#455667','xtick.color':'#455667'})
    fig,axs=plt.subplots(3,1,figsize=(12,6.9),sharex=True)
    fig.subplots_adjust(left=.11,right=.97,top=.84,bottom=.13,hspace=.26)
    fig.text(.11,.935,'Spiral wrapping   /   Simulated grip and web tension',size=19,weight='bold')
    fig.text(.11,.885,'Single G1 with two Sharpa Wave hands    ·    54 g dispenser    ·    Shaded intervals show six pads above 0.8 N',color='#455667')
    t=z['t']
    for a in axs:
        a.spines[['top','right','left']].set_visible(False)
        a.spines['bottom'].set_color('#c6d3df')
        a.grid(axis='y',color='#e3ebf2')
        a.set_xlim(0,7.96)
        for i,j in results['nominal']['simultaneous_all_six_over_0_8_N_s']:
            a.axvspan(i,j,color='#ffdc8c',alpha=.42,linewidth=0)
    f=z['fn'].reshape(-1,2,3)
    for i,name,c in [(0,'Right','#1166a6'),(1,'Left','#098375')]:
        axs[0].plot(t,np.minimum(f[:,i,0],f[:,i,1:].sum(1)),c=c,label=name,lw=1.65)
    axs[0].set_ylabel('Pinch force\n(N)')
    axs[0].set_ylim(-.15,8.7)
    axs[0].legend(frameon=False,ncol=2,loc='upper right',borderaxespad=.05)
    axs[1].plot(t,z['tension'],color='#7243ac',lw=1.65)
    axs[1].set_ylabel('Web tension\n(N)')
    axs[1].set_ylim(0,.85)
    for data,tag,c in [(z,'Feedback on','#098375'),(dict(np.load(folder/'nofb.npz')),'Feedback off','#c65236')]:
        err=np.linalg.norm(data['x']-CubicSpline(T,reels)(ease(t*25)),axis=1)*1000
        axs[2].plot(t,err,lw=1.65,color=c,label=tag)
    axs[2].set_ylabel('Roll error\n(mm)')
    axs[2].set_xlabel('Time (s)')
    axs[2].legend(loc='upper left',ncol=2,frameon=False)
    axs[2].set_xticks(np.arange(8))
    fig.text(.11,.025,'Reduced contact model. Arm motion is prescribed. Values are simulated, with no hardware calibration.',size=10,color='#526172')
    fig.savefig(folder/'forces.png',dpi=145)

