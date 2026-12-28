"""Quarter-speed replay with native normal impulses and right-index winding slip."""
import argparse
import math

import numpy as np
from PIL import ImageDraw

import iris_focus as prior
from bay_movie import WIND, gold, label, muted, require, teal, white
from cove_rates import COLORS, VERSIONS
from fern_focus import COLS, ROOT, START, header, layout as replay, run as render, validate
from maple_movie import ROLES, comparison, deltas, native_slip, verify_badges


def check_impulses(t, wave, event, hz):
    """Use every plotted step in [0,10) and [0,20), excluding the final endpoint."""
    a, b = prior.WINDOW_MS
    np.testing.assert_array_equal(t, np.arange(a*hz//1000, b*hz//1000+1)*1000./hz)
    require(wave.shape == t.shape and np.isfinite(wave).all()
            and wave[t == 0.].item() == event['first_N'], 'first sample of force curve')
    for ms in (10,20):
        samples = wave[(t >= 0.) & (t < ms)]
        require(len(samples) == event[f'samples_{ms}ms']
                and math.fsum(samples)*1000./hz == event[f'impulse_{ms}ms_mNs'],
                'displayed force does not integrate to impulse')


def describe(key, report):
    info, traces = prior.describe(key, report, metrics=deltas)
    rows = deltas(report)['right_index_slip']
    info.update(slip_pad='right_index', slip_window_s=list(WIND), slip_unit='mm',
                impulse_window_ms=[[0,10],[0,20]], impulse_unit='mN·s',
                impulse_endpoint='exclusive')
    for grid, pair, row, suffix, curves in zip(info['grids'], report['pairs'], rows,
                                              VERSIONS, traces, strict=True):
        grid['slip_change_pct'] = row['change_pct']
        for case, role, curve in zip((report['baseline'], key), ROLES, curves, strict=True):
            entry = pair[role+'_index_onset']
            require(grid[role]['release_sha256'] == entry['trace_sha256'], 'force trace changed')
            check_impulses(*curve, entry, grid['hz'])
            grid[role].update(index_onset=entry,
                              **native_slip(ROOT, case, suffix, pair, role, grid['hz']))
    return info, traces


def footer(draw, info):
    for x, grid in zip(COLS, info['grids'], strict=True):
        draw.line((x,1010,x+878,1010), fill='#34495a', width=2)
        label(draw,x,1044,'右食指绕带累计滑移   mm',23,white,True)
        a,b = (grid[role]['slip_mm'] for role in ROLES)
        label(draw,x+444,1044,f'{a:.5f}',27,gold,True,'rm')
        label(draw,x+480,1044,'→',23,muted,False,'mm')
        label(draw,x+516,1044,f'{b:.5f}',27,teal,True)
        diff = grid['slip_change_pct']
        delta = '0%' if diff == 0. else f'{diff:+.4f}%' if abs(diff)>=.00005 else f'{diff:+.2g}%'
        label(draw,x+878,1044,delta,25,teal if diff < 0. else white,True,'rm')


def xp(x, ms):
    a,b = prior.WINDOW_MS
    return x+436+442*(ms-a)/(b-a)


def chart(info, traces):
    layer = header(info, '紫色为左食指，白点为初触，竖线跟随当前帧')
    draw = ImageDraw.Draw(layer)
    top = info['force_limit_N']
    for x,grid,curves,color in zip(COLS,info['grids'],traces,COLORS,strict=True):
        label(draw,x,715,f"{grid['dt_ms']:.2f} ms",28,color,True)
        label(draw,x+150,715,'左食指冲量   mN·s',23,white,True)
        label(draw,x+436,715,'初触后法向力   N',23,white,True)
        label(draw,x+878,715,f"{grid['hz']:,} Hz",21,muted,False,'rm')
        for n,ms in enumerate((10,20)):
            label(draw,x+184+n*135,758,f'{ms} ms',21,muted,False,'mm')
        for i,((t,wave),role,title,col) in enumerate(zip(
                curves, ROLES, ('调整前','调整后'), (gold,teal), strict=True)):
            y = 810+108*i
            event = grid[role]['index_onset']
            label(draw,x,y,title,21,col,True)
            for n,ms in enumerate((10,20)):
                value = event[f'impulse_{ms}ms_mNs']
                label(draw,x+184+n*135,y,f'{value:.6f}',23,col,True,'mm')
            for h,value in ((y-38,top),(y+38,0.)):
                draw.line((x+436,h,x+878,h),fill='#41546a')
                label(draw,x+426,h,f'{value:g}',16,muted,False,'rm')
            for ms in (0,10,20):
                u = round(xp(x,ms))
                draw.line((u,y-38,u,y+38),fill='#63788d')
            pts = np.rint(np.c_[xp(x,t), y+38-76*wave/top]).astype(int).tolist()
            u,v = pts[np.flatnonzero(t == 0.).item()]
            draw.line([tuple(p) for p in pts],fill=col,width=3)
            draw.ellipse((u-5,v-5,u+5,v+5),fill=white)
        for ms in (0,5,10,15,20):
            label(draw,round(xp(x,ms)),985,f'{ms} ms',17,muted,False,'mm')
    footer(draw,info)
    return layer


def layout(i, images, layer, info):
    frame = replay(i,images,layer,info,jerk_cursor=False)
    draw = ImageDraw.Draw(frame)
    for x,grid in zip(COLS,info['grids'],strict=True):
        for j,role in enumerate(ROLES):
            ms = (START+i)*10 - grid[role]['touchdown']['start_s']*1000
            if prior.WINDOW_MS[0] <= ms <= prior.WINDOW_MS[1]:
                u,y = round(xp(x,ms)),810+108*j
                draw.line((u,y-40,u,y+40),fill=white,width=2)
    return frame


def verify(key):
    verify_badges(ROOT,key,True)
    expected,_ = describe(key,comparison(ROOT,key))
    validate(ROOT/(key+'_verified'),expected)


def run(key):
    render(key, compare=comparison, badges=verify_badges, inspect=describe, paint=chart,
           compose=layout)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('key')
    parser.add_argument('--verify-only',action='store_true')
    args = parser.parse_args()
    (verify if args.verify_only else run)(args.key)
