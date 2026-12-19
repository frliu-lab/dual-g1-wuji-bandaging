"""Draw the recorded, unfiltered signed winding loads in the two time grids."""
from winding_evidence import BASE,check
import numpy as np
import sys

def plot(key):
    check(key)
    data=np.load(BASE/(key+'_loads.npz'))
    rows=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 518" role="img" aria-labelledby="title">',
          '<title id="title">Final roll transfer and release, before and after adjustment, each at two integrator step sizes. Positive indicates tension.</title>',
          '<rect width="1080" height="518" rx="15" fill="#0d1928"/>',
          '<g font-family="system-ui,sans-serif" fill="#edf4ff">']
    def label(x,y,value,size=17,color='#e2edf5',anchor='start',weight=400):
        rows.append(f'<text x="{x}" y="{y}" fill="{color}" font-weight="{weight}" font-size="{size}" text-anchor="{anchor}">{value}</text>')
    def line(x1,y1,x2,y2,c,w=1):
        rows.append(f'<path d="M{x1},{y1} L{x2},{y2}" stroke="{c}" stroke-width="{w}"/>')
    old,new,pink='#ffbf79','#56e2ca','#e28c9e'
    label(38,46,'Fourth handoff  /  roll tension (N)',26,weight=650)
    for i,(color,string) in enumerate([(old,'Previous'),(new,'Revised'),(pink,'0.05 N floor')]):
        x=612+141*i
        line(x,39,x+27,39,color,3)
        label(x+34,45,string,16)
    for i,(suf,dt) in enumerate([('',.0005),('Half',.00025)]):
        start=78+i*520
        px=lambda t:start+446*(t-12.05)/.5
        py=lambda v:413-v*1000
        label(start,103,f'{dt*1000:.2f} ms',21,weight=650)
        for v in (0,.05,.10,.15,.20,.25):
            line(start,py(v),start+446,py(v),pink if v==.05 else '#294357')
            label(start-9,py(v)+5,f'{v:.2f}',14,'#bdcedc','end')
        for t in np.arange(12.1,12.55,.1):
            line(px(t),413,px(t),420,'#7892aa')
            label(px(t),441,f'{t:.1f}',16,'#bdcedc','middle')
        for j,(name,color) in enumerate([('drape2',old),(key,new)]):
            force=data[name+suf+'_force']
            step=np.arange(round((12.05-5.60)/dt),1+round((12.55-5.60)/dt))
            y=force[step]
            x=step*dt+5.60
            if min(y)<0 or max(y)>.274:raise ValueError('outside plot limits')
            path=' '.join(f'{px(t):.2f},{py(v):.2f}' for t,v in zip(x,y))
            rows.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.4" points="{path}"/>')
            m=y.argmin()
            rows.append(f'<circle fill="{color}" stroke="#0d1928" stroke-width="1.5" r="5" cx="{px(x[m])}" cy="{py(y[m])}"/>')
            label(start+209+j*121,102,f'{y.min():.4f} N',18,color)
    label(540,490,'Elapsed time (s)    /    Every solver step shown. Markers indicate the minimum in this window.',17,'#bdcedc','middle')
    rows.append('</g></svg>')
    (BASE/(key+'_window.svg')).write_text('\n'.join(rows))
if __name__=='__main__':plot(sys.argv[1])

