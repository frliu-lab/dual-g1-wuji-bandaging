"""Offline, synchronized A/B player. References only the two local verified movies."""
from pathlib import Path
import argparse
from occl_plan import FEED,OUT,BASE,sha
from occl_accept import read,require,protection


def page(key):
    result=read(OUT/(key+'_results.json'))
    path=FEED/(key+'_verified')
    file='Human_G1_Sharpa_body.mp4'
    require(key.isalnum() and result['case']==key and result['passed'] and
            result['baseline_files']==protection(),'baseline or case mismatch')
    audit,=read(path/'body_checks.json')
    require(audit['trial']==key and audit['sha256']==sha(path/file)
        and audit['source_matches']==200 and audit['robot_matches']==2200
        and audit['fps']==25 and audit['frames']==800,'master mismatch')
    baseline=FEED/(BASE+'_verified')
    before,=read(baseline/'body_checks.json')
    for field in ('frames','fps','size','body_frame_indices','source_output_range','source_sha256'):
        require(before[field]==audit[field],field)
    require(before['sha256']==sha(baseline/file),'incorrect A/B selection')
    report=[]
    for trial in result['checks']:
        a,b=[trial['measured'][name] for name in ('baseline','retarget')]
        def values(item):
            return (item['fourth_left_jerk']['peak'],item['fourth_left_contact']['index_first_N'],
                    item['fourth_left_contact']['index_impulse_10_20_mNs'][1],item['max_axial_mm'],
                    max(item['slip_mm_RL_tripods']),item['tension_min_max_N'][0])
        report.append([values(a),values(b)])
    rows=[]
    for i,(title,unit) in enumerate([('第四次交接左手关节加加速度峰值','rad/s³'),('左食指初触力','N'),
                                    ('初触后 20 ms 冲量','mN·s'),('卷轴最大轴向偏移','mm'),
                                    ('单指最大累计滑移','mm'),('绕带最低张力','N')]):
        cells=''
        for old,new in report:
            d=0 if i==0 else 3
            cells+=f'<td><span>{old[i]:.{d}f}</span> → <strong>{new[i]:.{d}f}</strong></td>'
        rows.append(f'<tr><td>{title} <span>{unit}</span></td>{cells}</tr>')
    path.joinpath('compare.html').write_text(HTML.replace('@OLD',BASE).replace('@NEW',key)
        .replace('@ROWS',''.join(rows)),encoding='utf-8')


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
@media(max-width:880px){main{grid-template-columns:1fr}body{font-size:13px}h1{font-size:22px}}
</style>
<header><h1>螺旋包扎 · 同帧对照</h1><span>单台 G1 ／ 双 Sharpa Wave ／ JointWBC</span>
<a href="Human_G1_Sharpa_occl_focus.mp4">查看 8 秒手部重建</a></header>
<p>两侧均为 0.25 ms 仿真，25 帧/秒。真人近景仅覆盖 5.60 至 13.60 秒，其他时段显示双臂俯视。点击视频可放大。</p>
<main><section><span>对照版 · @OLD</span><video muted playsinline preload="auto" src="../@OLD_verified/Human_G1_Sharpa_body.mp4"></video></section>
<section><b>遮挡补全与交接缓冲 · @NEW</b><video muted playsinline preload="auto" src="Human_G1_Sharpa_body.mp4"></video></section></main>
<input id="seek" aria-label="位置" type="range" min="0" max="799" value="0">
<nav><button id="play">播放</button><button data-step="-1">上一帧</button><button data-step="1">下一帧</button>
<select aria-label="速度"><option value="1">原速</option><option value=".5">半速</option><option value=".25">四分之一速</option></select>
<output>0.00 / 32.00 s</output><button data-sec="0">起点</button><button data-sec="5.6">绕带</button><button data-sec="11.6">第四次交接</button><button data-sec="28.4">松手后</button></nav>
<table><thead><tr><th>指标 · 对照版 → 新版</th><th>0.5 ms 步长</th><th>0.25 ms 步长</th></tr></thead><tbody>@ROWS</tbody></table>
<p>数值来自两次独立仿真。瞬时峰值取自求解器原始采样，视频帧率不足以直接量出毫秒级冲击。单目手部估计与模拟触觉均未经实机验证。</p>
<script>
const pair=[...document.querySelectorAll('video')], [old,now]=pair, button=document.querySelector('#play'),
seek=document.querySelector('#seek'), label=document.querySelector('output');
let active=false;
function draw(t){seek.value=Math.min(799,Math.floor(t*25+.0001));label.value=t.toFixed(2)+' / 32.00 s'}
function stop(){active=false;pair.forEach(v=>v.pause());button.textContent='播放'}
function jump(t){stop();const goal=Math.min(799,Math.max(0,Math.round(t*25)))/25;
pair.forEach(v=>v.currentTime=goal);draw(goal)}
function step(){if(!active)return;draw(now.currentTime);if(Math.abs(old.currentTime-now.currentTime)>.041&&!old.seeking)old.currentTime=now.currentTime;requestAnimationFrame(step)}
button.onclick=async()=>{if(active)return stop();if(now.ended)jump(0);active=true;button.textContent='暂停';
try{await Promise.all(pair.map(v=>v.play()));requestAnimationFrame(step)}catch(e){stop()}};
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
