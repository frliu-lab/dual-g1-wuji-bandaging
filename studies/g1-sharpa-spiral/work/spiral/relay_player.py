"""Offline two-run player. All videos and decision records stay local."""
import argparse
import math
from relay_focus import FILE, LOG, MASTER, check_case, provenance


def indicators(item):
    onset = item['fourth_left_contact']
    ten, twenty = onset['index_impulse_10_20_mNs']
    numbers = (item['fourth_left_jerk']['peak'], item['jerk_rms_rad_s3_RL'][1],
               onset['index_first_N'], ten, twenty, item['max_axial_mm'],
               max(item['slip_mm_RL_tripods']), item['tension_min_max_N'][0], item['uncut_min_N'])
    if not all(math.isfinite(v) and v >= 0. for v in numbers) or ten > twenty:
        raise ValueError('Invalid paired measurements')
    return numbers


def comparison_rows(checks):
    if [c['hz'] for c in checks] != [2000, 4000]:
        raise ValueError('Incorrect time steps or row order')
    report = [[indicators(c['measured'][name]) for name in ('baseline', 'retarget')]
              for c in checks]
    rows = []
    for i, (title, unit, decimals) in enumerate((
            ('第四次交接左手关节加加速度峰值', 'rad/s³', 1), ('左手全程加加速度 RMS', 'rad/s³', 2),
            ('第四次交接左食指初触力', 'N', 4), ('初触后 10 ms 冲量', 'mN·s', 3),
            ('初触后 20 ms 冲量', 'mN·s', 3), ('卷轴最大轴向偏移', 'mm', 3),
            ('单指最大累计滑移', 'mm', 3), ('绕带最低张力', 'N', 4), ('剪断前最低张力', 'N', 4))):
        cells = ''.join(f'<td><span>{a[i]:.{decimals}f}</span> → <strong>{b[i]:.{decimals}f}</strong></td>'
                        for a, b in report)
        rows.append(f'<tr><td>{title} <span>{unit}</span></td>{cells}</tr>')
    return ''.join(rows)


def force_plots(key, report):
    """Read unfiltered physics samples. Compare relative to the same event in each run."""
    import numpy as np
    from relay_plan import FEED, BASE, sha
    from relay_quality import onset
    from relay_accept import require
    rows = []
    for check, suffix in zip(report['checks'], ('', 'Half'), strict=True):
        hz = check['hz']
        curves = []
        for name, label in [(BASE+suffix, 'baseline'), (key+suffix, 'retarget')]:
            src = FEED/(name+'.npz')
            digest = report['baseline_files'][name] if label=='baseline' else check['sha256']
            require(sha(src) == digest, 'mismatched trace')
            with np.load(src) as z:
                values = check['measured'][label]
                touch = onset(z['release_trace'], hz)
                require(touch == values['fourth_left_contact'], 'mismatched contact')
                start = round((touch['first_time_s'] - 5.6) * hz)
                force = z['release_trace'][start:start+hz//50,1]
                impulse = np.r_[0, np.cumsum(force) * (1000/hz)]
                cut = z['uncut_projection'][-hz//25:]
                require(float(cut.min()) == values['uncut_min_N'], 'cut dip outside plot')
                np.testing.assert_allclose(impulse[[hz//100,hz//50]], touch['index_impulse_10_20_mNs'])
                curves.append((impulse, cut))
        rows.append(curves)

    def graph(mode, title, scale, unit, ticks):
        parts = [f'<section><h3>{title} <span>／ {unit}</span></h3>']
        for curves,hz in zip(rows,(2000,4000),strict=True):
            a,b = (z[mode] for z in curves)
            if max(a.max(),b.max()) > scale or min(a.min(),b.min()) < 0:
                raise ValueError('force outside chart')
            parts.append(f'<svg viewBox="0 0 540 144" role="img" aria-label="{title} {1000/hz:g} 毫秒步长">')
            parts.append('<path d="M52 12H506 M52 62H506 M52 112H506 M279 12V112" stroke="#30455b" fill="none"/>')
            for i,num in enumerate(ticks):
                x=52+i*227
                parts.append(f'<text x="{x}" y="133" text-anchor="middle">{num} ms</text>')
            for i in range(3):
                parts.append(f'<text x="42" y="{117-50*i}" text-anchor="end">{i*.5*scale:g}</text>')
            for y,color in zip((a,b),('#e8aa62','#74e0c0'),strict=True):
                t = np.arange(len(y))/(len(y)-1+mode)
                path = ' '.join(f'{52+454*u:.2f},{112-100*v/scale:.2f}' for u,v in zip(t,y,strict=True))
                parts.append(f'<polyline fill="none" points="{path}" stroke="{color}" stroke-width="2.4" stroke-linejoin="round"/>')
            parts.append(f'<text x="64" y="31" fill="#fff">步长 {1000/hz:g} ms</text></svg>')
        return ''.join(parts)+'</section>'

    return (graph(0,'第四次交接 · 左食指累计冲量',4,'mN·s',[0,10,20]) +
            graph(1,'剪断前 · 绷带张力',.5,'N',[-40,-20,0]))


def page(key):
    from relay_plan import FEED, OUT, BASE, sha
    from relay_accept import read, require, protection
    check_case(key)
    path, audit, decision = provenance(key)
    result = read(OUT/(key+'_results.json'))
    require(result['case'] == key and result['baseline'] == BASE and result['passed'] is True
            and result['baseline_files'] == protection(), 'baseline or case mismatch')
    require(all(result[k] == v for k, v in decision.items() if k != 'checks')
            and all(all(r[k] == v for k, v in d.items()) for r, d in
                    zip(result['checks'], decision['checks'], strict=True)), 'inconsistent paired decision')
    focus = read(path/LOG)
    require(focus['local_only'] and focus['case'] == key and focus['master_sha256'] == audit['sha256']
            and focus['frames'] == 200 and focus['fps'] == 25 and focus['sha256'] == sha(path/FILE)
            and focus['simulation_ticks'] == audit['body_frame_indices'][140:340]
            and focus['tripod_force_N_RL'] == audit['winding']['tripod_force_N_RL'],
            'focus mismatch')
    baseline = FEED/(BASE+'_verified')
    before, = read(baseline/'body_checks.json')
    for field in ('frames', 'fps', 'size', 'body_frame_indices', 'source_output_range', 'source_sha256'):
        require(before[field] == audit[field], field)
    require(before['trial'] == BASE and before['sha256'] == sha(baseline/MASTER), 'incorrect A/B selection')
    rows = comparison_rows(result['checks'])
    first = result['checks'][1]['measured']['retarget']['fourth_left_contact']['first_time_s']
    handoffs = audit['winding']['overlap_s']
    require(len(handoffs) == 4 and all(5.6 <= a < b <= 13.6 for a, b in handoffs)
            and 5.6 <= first < 13.6, 'unexpected handover times')
    buttons = ''.join(f'<button data-sec="{(first if i == 4 else a)-.28:.4f}">第 {i} 次交接</button>'
                      for i, (a, _) in enumerate(handoffs, 1))
    content = HTML.replace('@OLD', BASE).replace('@NEW', key).replace('@FOCUS', FILE)
    content = content.replace('@ROWS', rows).replace('@HANDOFFS', buttons).replace('@PLOTS',force_plots(key,result))
    with (path/'compare.html').open('x', encoding='utf-8') as page_file:
        page_file.write(content)


HTML="""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>螺旋包扎 · 同帧对照</title>
<style>
:root{color-scheme:dark;--mint:#74e0c0}
body{font:15px/1.6 system-ui,"Microsoft YaHei",sans-serif;background:#09111c;color:#eff3f7;margin:auto;padding:2.2vw;max-width:1760px}
span,p{color:#a5b8c8} b,strong{color:var(--mint)}
header,nav{display:flex;gap:12px;align-items:center;flex-wrap:wrap}
h1{font-size:26px;margin:0 auto 0 0} p{margin:.5em 0 1em}
main{display:grid;grid-template-columns:1fr 1fr;gap:16px} section{min-width:0}
video{display:block;width:100%;margin:6px 0;background:#0e1c2a}
button,select,a{font:inherit;color:inherit;background:#182b3b;padding:6px 12px;border:1px solid #38526a;border-radius:6px;cursor:pointer;text-decoration:none}
button:hover,button:focus,a:hover{color:var(--mint)}
#play{background:var(--mint);color:#071e1c;font-weight:bold;min-width:5em}
input{display:block;width:100%;accent-color:var(--mint);margin:12px 0}
output,td{font-variant-numeric:tabular-nums}
table{border-collapse:collapse;width:100%;margin-top:20px}tr{border-bottom:1px solid #21384c}th,td{padding:6px;text-align:left}
svg{display:block;width:100%;fill:#adc0d2;font:13px system-ui}h3{font-weight:500;font-size:17px;margin:.5em 0}aside{margin-top:18px;border-top:1px solid #294054;padding-top:16px}
@media(max-width:880px){main{grid-template-columns:1fr}body{font-size:13px}h1{font-size:22px}}
</style>
<header><h1>螺旋包扎 · 同帧对照</h1><span>单台 G1 ／ 双 Sharpa Wave ／ JointWBC</span>
<a href="@FOCUS">查看 8 秒手部重建</a></header>
<p>两侧均为 0.25 ms 仿真，25 帧/秒。真人近景仅覆盖 5.60 至 13.60 秒，其他时段显示双臂俯视。新版显示双手拇指、食指和中指的仿真法向力之和。点击视频可放大。</p>
<main><section><span>对照版 · @OLD</span><video muted playsinline preload="auto" src="../@OLD_verified/Human_G1_Sharpa_body.mp4"></video></section>
<section><b>双手交接优化 · @NEW</b><video muted playsinline preload="auto" src="Human_G1_Sharpa_body.mp4"></video></section></main>
<input id="seek" aria-label="位置" type="range" min="0" max="799" value="0">
<nav><button id="play">播放</button><button data-step="-1">上一帧</button><button data-step="1">下一帧</button>
<select aria-label="速度"><option value="1">原速</option><option value=".5">半速</option><option value=".25">四分之一速</option></select>
<output>0.00 / 32.00 s</output><button data-sec="0">起点</button><button data-sec="5.6">绕带</button>@HANDOFFS<button data-sec="28.4">松手后</button></nav>
<aside><span style="color:#e8aa62">━ 对照版</span>　<b>━ 新版</b>　<span>按每次仿真的初触或剪断时刻对齐。曲线来自仿真原始采样。</span></aside>
<main>@PLOTS</main>
<table><thead><tr><th>指标 · 对照版 → 新版</th><th>0.5 ms 步长</th><th>0.25 ms 步长</th></tr></thead><tbody>@ROWS</tbody></table>
<p>两版都在两种步长下独立仿真。初触力和冲量来自求解器原始采样，画面的力值每 40 ms 更新一次。单目手部估计与模拟触觉均未经实机验证。</p>
<script>
const pair=[...document.querySelectorAll('video')], [old,now]=pair, button=document.querySelector('#play'),
seek=document.querySelector('#seek'), label=document.querySelector('output');
let active=false, tick=0;
function draw(t){seek.value=Math.min(799,Math.floor(t*25+.0001));label.value=t.toFixed(2)+' / 32.00 s'}
function stop(){active=false;cancelAnimationFrame(tick);pair.forEach(v=>v.pause());button.textContent='播放'}
function jump(t){stop();const goal=Math.min(799,Math.max(0,Math.round(t*25)))/25;
pair.forEach(v=>v.currentTime=goal);draw(goal)}
function step(){if(!active)return;draw(now.currentTime);if(Math.abs(old.currentTime-now.currentTime)>.02&&!old.seeking)old.currentTime=now.currentTime;tick=requestAnimationFrame(step)}
button.onclick=async()=>{if(active)return stop();if(now.ended)jump(0);active=true;button.textContent='暂停';
try{await Promise.all(pair.map(v=>v.play()));tick=requestAnimationFrame(step)}catch(e){stop();label.value='请检查本地视频文件'}};
pair.forEach(v=>{v.onclick=()=>v.requestFullscreen();v.onended=stop});
document.querySelector('select').onchange=e=>pair.forEach(v=>v.playbackRate=+e.target.value);
document.querySelectorAll('[data-step]').forEach(b=>b.onclick=()=>jump((+seek.value+Number(b.dataset.step))/25));
document.querySelectorAll('[data-sec]').forEach(b=>b.onclick=()=>jump(+b.dataset.sec));
seek.oninput=()=>jump(+seek.value/25);
now.onloadedmetadata=()=>{if(!active&&now.currentTime===0)jump(5.6)};
</script></html>"""


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('key')
    page(p.parse_args().key)
