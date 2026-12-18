"""Update the short study record only after the paired reports match the film."""
from pathlib import Path
import sys,json,hashlib,shutil
here=Path(__file__).resolve().parent
work=here.parents[1]/'outputs/video_retarget/dex'
def select(name):
    tag=work/(name+'_comparison')
    assert json.loads((tag/'video_source.json').read_text())['sha256']==hashlib.sha256((work/(name+'.npz')).read_bytes()).hexdigest()
    for f in ('hand_review.mp4','review_preview.mp4','video_checks.json','video_source.json','robot_25Hz.npz'):
        shutil.copyfile(tag/f,work/f)
    for f in tag.glob('review_*.jpg'):shutil.copyfile(f,work/f.name)
def record(key):
    summary=json.loads((work/'summary.json').read_text())
    a,b,c=[summary[name] for name in ('original',key,key+'Half')]
    cfg=json.loads((work/(key+'_audit.json')).read_text())['config']
    assert a['key']=='original' and b['wbc_pass'] and c['wbc_pass']
    path=here/'HANDS.md'
    text=path.read_text(encoding='utf8').split('## Recorded comparison')[0]
    h=f"""## Recorded comparison

[32 second diagnostic](../../outputs/video_retarget/dex/review_preview.mp4) · [Paired report](../../outputs/video_retarget/dex/summary.json) · [25 Hz robot states](../../outputs/video_retarget/dex/robot_25Hz.npz) · [Screened trials](../../outputs/video_retarget/dex/sweep.json)

Both {key} trials passed the original per-trial WBC criteria. Neither passed the stricter visual contact review. The baseline and revised runs use the same nominal 118 mm strip. The revised contact model uses a quadrature spring of {cfg['density']:.1f} N/m and axial friction coefficient {cfg['mu']:.2f} in place of the baseline assumption of 0.90. The comparison includes motion, contact modeling and friction changes. It cannot isolate the effects of any one change.

| Metric | Earlier motion | Revised 0.50 ms | Revised 0.25 ms |
|---|---:|---:|---:|
"""
    for label,fn in [('Longest near-static interval, right hand (s)', lambda x:x['motion']['right']['longest_static_s']),
                      ('Longest near-static interval, left hand (s)', lambda x:x['motion']['left']['longest_static_s']),
                      ('Peak finger/palm intersection (mm)', lambda x:x['finger_palm_mm']),
                      ('Peak joint hardware/palm overlap (mm)', lambda x:x['hardware_interface_mm']),
                      ('Frames with any visual hand/cloth overlap',lambda x:x['cloth']['positive']),
                      ('Frames with visual hand/cloth overlap above 1 mm',lambda x:x['cloth']['above_1mm']),
                      ('Maximum visual hand/cloth intrusion (mm)',lambda x:x['cloth']['max_mm']),
                      ('Mean over 800 frame maxima (mm)',lambda x:x['cloth']['mean_mm']),
                      ('Minimum visual finger/tool gap (mm)',lambda x:x['gaps_mm']['tool_visual']),
                      ('Minimum visual hand/elbow gap (mm)',lambda x:x['gaps_mm']['elbow'])]:
        def fmt(v):return str(v) if isinstance(v,int) else f'{v:.3f}'
        h+='| '+label+' | '+' | '.join(fmt(fn(x)) for x in [a,b,c])+' |\n'
    h+=f"""
The paired WBC check, including timestep consistency, returned **{summary['paired_wbc_pass']}**. The two step sizes had at least {min(b['wbc']['min_overlap_ms'],c['wbc']['min_overlap_ms'])} ms of overlapping loaded grip at each exchange and a maximum loaded axial deviation of {max(b['wbc']['max_loaded_axial_deviation_mm'],c['wbc']['max_loaded_axial_deviation_mm']):.3f} mm. The end retained at least {min(b['wbc']['min_bonds_after_press'],c['wbc']['min_bonds_after_press'])} of 11 edge bonds for at least {min(b['wbc']['release_s'],c['wbc']['release_s']):.3f} s after release.

Peak web tension reached {c['wbc']['tension_range_N'][1]:.6f} N at the smaller step against a 1.5 N limit. This leaves negligible margin. At 12.80 s the largest sampled intersection involves the left distal thumb and the emerging web. The compliant cap is assessed separately from that mesh. The closest cap/cloth overlap is {max(-b['gaps_mm']['cloth_cap'],-c['gaps_mm']['cloth_cap']):.3f} mm across the pair.

Intersections remain near the moving feed line during the four exchanges. Internal joint geometry also overlaps. The timing and contact figures do not establish human-like motion, safe forces or real-world readiness. The two step sizes differ by up to {summary['max_roll_difference_mm']:.3f} mm in roll position and {summary['max_tool_difference_mm']:.3f} mm at the scissor endpoints.

A separate grasp test exposed premature disturbance of the upright roll near 1.19 s, before steady pinch. The `pick` variants complete the left preshape earlier and preserve the original approach until the roll clears the table. The comparison uses the full episode, including this approach. The near-static measure decreases for both hands. Peak acceleration and smoothness do not improve uniformly, especially on the right hand.

The selected trial uses the archived reference offsets. To regenerate references from scratch use the fitting steps above, followed by `python work/spiral/dex_cup.py` and `python work/spiral/dex_pick.py`. The commands below run the paired simulations and audits from the existing local prerequisites.

```powershell
python work/spiral/dex_audit.py original
python work/spiral/dex_check.py {key} --simulate --hands
python work/spiral/dex_check.py {key}Half --simulate --hands
python work/spiral/dex_review.py {key}
python work/spiral/dex_review.py {key}Half --measure
python work/spiral/dex_moviecheck.py
python work/spiral/dex_report.py {key} {key}Half
```
"""
    path.write_text(text.rstrip()+'\n\n'+h,encoding='utf8')
if __name__=='__main__':
    if '--select' in sys.argv:select(sys.argv[1])
    else:record(sys.argv[1])
