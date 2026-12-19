"""Audit visible Sharpa links, spherical pads and rendered scissor handles.

Every test uses the recorded full body state. The verifier does not rely on
MuJoCo's collision pair filters or the viewer's camera. Negative gaps denote
overlap. The visible ribbon uses the same cell diagonals as the viewer.
Closest-point distances to spherical pads are analytic. Visual link tests
sample cloth triangles and handle centerlines and therefore give estimates.
Mesh interior tests use generalized winding numbers on the supplied STLs.
"""
from functools import lru_cache
from pathlib import Path
import argparse
import json

import igl
import mujoco as mj
import numpy as np


def handles(m, d, C, R, a, original=False):
    """Return the actual individual handle capsule endpoints and radii."""
    ex, ey, ez = R.T
    seg = []
    phi = np.arange(12) * (2 * np.pi / 12)
    circle = np.outer(np.cos(phi), ey) + np.outer(np.sin(phi), ez)
    for i in (0, 1):
        ang = i * a
        bx = np.cos(ang) * ex - np.sin(ang) * ey
        by = np.sin(ang) * ex + np.cos(ang) * ey
        face = (i * 2 - 1) * ez * .00055
        g = d.geom_xpos[m.geom(f'grip{i}').id]
        knee = C + face * 5 + bx * (.063 if i else .086) - by * .055
        seg.extend([(f'neck{i}', C + face, knee, .0035),
                    (f'neck{i}', knee, g, .004),
                    (f'grip{i}', g - .018 * ey, g + .018 * ey, .0055)])
        for yy in ([-.012, .012] if i else [0.]):
            edge = g + yy * ey + (.0058 if original else .0034) * circle
            x = .0067 if original else np.sqrt(.0053**2 - ((edge-g) @ ez)**2)[:, None]
            edge += x * (1 if i == 0 else -1) * ex
            for n in range(12):
                seg.append((f'rim{i}', edge[n-1], edge[n], .00095 if original else .00028))
        seg.append((f'foot{i}', g - .014*ey + .020*ez, g + .014*ey + .020*ez, .006))
        for side in (-1, 1):
            p = g + .014 * ey * side
            seg.append((f'foot{i}', p, p + .020*ez, .0046))
    seg.append(('hub', C + .035*ex - .017*ey, C + .035*ex - .017*ey + .02*ez, .005))
    seg.append(('hub', C + .027*ex - .017*ey + .020*ez, C + .051*ex - .017*ey + .020*ez, .006))
    return seg


@lru_cache(maxsize=8)
def parts(m, side):
    gids = []
    cache = {}
    for i in range(m.ngeom):
        name = m.geom(i).name
        if not name.startswith(side + '_'):
            continue
        if name.endswith('_cap'):
            gids.append(i)
        elif m.geom_group[i] == 1 and name.endswith('_visual'):
            mi = m.geom_dataid[i]
            if mi < 0:
                continue
            v = m.mesh_vertadr[mi]
            f = m.mesh_faceadr[mi]
            verts = m.mesh_vert[v:v+m.mesh_vertnum[mi]].astype(float)
            faces = m.mesh_face[f:f+m.mesh_facenum[mi]].astype(np.int64)
            tree = igl.AABB()
            tree.init(verts, faces)
            gids.append(i)
            cache[i] = verts, faces, tree, verts.min(0), verts.max(0)
    if not gids:
        raise ValueError(f'No hand geoms found for {side}')
    return gids, cache


def signed(mesh, query):
    verts, faces, tree, _, _ = mesh
    sq, ii, near = tree.squared_distance(verts, faces, query)
    tri = verts[faces[ii]]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    # The closest incident face can give a false sign at a concave edge.
    # Test the winding number for candidate interior points.
    inside = np.sum((query-near)*normal, axis=1) < 0
    result = np.sqrt(sq)
    if inside.any():
        winding = abs(igl.winding_number(verts, faces, query[inside]))
        result[inside] *= np.where(winding > .5, -1., 1.)
    return result, near


def sample_vis(m, d, seg, spacing):
    a = np.array([p for _, p, _, _ in seg])
    b = np.array([q for _, _, q, _ in seg])
    r = np.array([r for _, _, _, r in seg])
    u = b - a
    lengths2 = np.sum(u*u, axis=1)
    n = np.ceil(np.sqrt(lengths2)/spacing).astype(int) + 1
    k = np.repeat(np.arange(len(n)), n)
    frac = (np.arange(len(k)) - np.repeat(np.cumsum(n)-n, n))/(n[k]-1)
    samples = a[k] + frac[:, None]*u[k]
    for side in ('right', 'left'):
        gids, cache = parts(m, side)
        for i in gids:
            name = m.geom(i).name
            p = d.geom_xpos[i]
            t = np.clip(np.sum((p-a)*u, axis=1)/lengths2, 0., 1.)
            broad = np.linalg.norm(p - a - u*t[:, None], axis=1) - r
            rad = m.geom_rbound[i]
            if np.min(broad) > rad + .003:
                continue
            if i not in cache:
                for h in np.flatnonzero(broad <= rad + .003):
                    yield name, seg[h][0], float(1000*(broad[h]-rad))
            else:
                s = samples - p
                test = np.sum(s*s, axis=1) < (rad + .003 + r[k])**2
                if not test.any():
                    continue
                rel = s[test] @ d.geom_xmat[i].reshape(3, 3)
                selected = k[test]
                dist = signed(cache[i], rel)[0] - r[selected]
                for h in np.unique(selected[dist < .003]):
                    yield name, seg[h][0], float(1000*dist[selected == h].min())


@lru_cache(maxsize=32)
def weights(grid):
    return np.array([(i, j, grid-i-j) for i in range(grid+1)
                     for j in range(grid+1-i)])/grid


@lru_cache(maxsize=256)
def cells(rows, opened):
    # The viewer uses two triangles per quad and reconnects uncut columns.
    p = np.arange(rows)[:, None]*11 + np.arange(10)
    p = p.ravel()
    F = p[:, None] + np.array([0, 11, 1, 1, 11, 12])
    F = F.reshape(-1, 3).astype(np.int64)
    ids = np.arange(len(F))
    if opened:
        take = (ids < 55*20) | (ids >= 55*20 + 2*min(10, opened))
        F, ids = F[take], ids[take]
    return F, ids


def fabric(m, d, web, rows, opened, side, grid, include_caps, surface=None):
    if rows < 1:
        return
    if rows >= len(web) or web.shape[1:] != (11, 3) or grid < 1 or not 0 <= opened <= 11:
        raise ValueError("Invalid ribbon dimensions or cut state")
    gids, cache = parts(m, side)
    uv = weights(grid)
    V = web[:int(rows)+1].reshape(-1, 3).astype(float)
    if not np.isfinite(V).all():
        raise ValueError("Nonfinite cloth vertex")
    F, ids = cells(int(rows), int(opened))
    if surface is not None:
        V,F,ids = surface
    xyz = V[F]
    tri_min, tri_max = xyz.min(1), xyz.max(1)
    for i in gids:
        if i not in cache and not include_caps:
            continue
        p = d.geom_xpos[i]
        Q = d.geom_xmat[i].reshape(3, 3)
        rad = m.geom_rbound[i]
        idx = np.flatnonzero(np.all((tri_min <= p+rad+.002) & (tri_max >= p-rad-.002), axis=1))
        if not len(idx):
            continue
        if i not in cache:
            sq, ii, near = igl.point_mesh_squared_distance(p[None, :], V, F[idx])
            val = np.sqrt(sq[0]) - rad
            tri = idx[ii[0]]
            normal = (p - near[0])/max(np.sqrt(sq[0]), 1.e-12)
            point = p - rad*normal
        else:
            mesh = cache[i]
            low, high = mesh[-2:]
            X = (uv @ xyz[idx]).reshape(-1, 3)
            query = (X-p) @ Q
            valid = np.flatnonzero(np.all((query >= low-.002) & (query <= high+.002), axis=1))
            if not len(valid):
                continue
            vals, near = signed(mesh, query[valid])
            loc = vals.argmin()
            val = vals[loc]
            tri = idx[valid[loc]//len(uv)]
            point = near[loc] @ Q.T + p
            normal = (point-X[valid[loc]])/val if abs(val) > 1.e-12 else np.zeros(3)
        if val < .002:
            cell = int(ids[tri])
            yield i, float(val), cell//20, (cell%20)//2, point, normal


def closest(m, d, web, rows, opened, side='right', grid=4, surface=None):
    """Deepest visual mesh witness per hand link, within 2 mm, in SI.

    The normal points along the direction that increases clearance when
    translating the hand relative to the current cloth. The cloth is held
    fixed for this linearization. The elastic cap contacts are excluded
    here and assessed separately in the offline audit.
    """
    for i, gap, row, col, point, normal in fabric(m,d,web,rows,opened,side,grid,False,surface):
        yield m.geom(i).name, int(m.geom_bodyid[i]), 'cloth', point, normal, gap


def stage(t):
    for end,phase in [(5.6,'leader'),(13.6,'winding'),(20.48,'hold'),
                      (20.62,'cut'),(24.8,'return'),(32.01,'press')]:
        if t<end:return phase
    return 'end'


def audit(z,hz=25,start=0.,end=32.,grid=10,rim='conformal',cloth=True,tools=True,spacing=.2):
    rate=100 if cloth else 500
    if hz<=0 or rate%hz or grid<1 or spacing<=0:
        raise ValueError(f'hz must divide {rate}, grid and spacing must be positive')
    if not 0 <= start <= end <= 32 or not (cloth or tools) or rim not in ('original','conformal'):
        raise ValueError('Invalid audit window or geometry')
    from manual_scene import build
    from manual_audit import settools
    m=build('bare',web=True,tools=True)
    d=mj.MjData(m)
    assert len(z['body_q'])==16001 and len(z['web'])==3201
    assert z['body_q'].shape[1]==m.nq and z['web'].shape[2:]==(11,3)
    if not np.isfinite(z['body_q']).all() or not np.isfinite(z['tool']).all():
        raise ValueError('Nonfinite body or tool state')
    tool_results={}
    cloth_results={}
    counts={'scissors':0,'fabric':0}
    for frame in range(int(np.ceil(start*hz)),int(np.floor(end*hz))+1):
        j=frame*(500//hz)
        t=frame/hz
        if j<0 or j>16000:continue
        d.qpos[:]=z['body_q'][j]
        C,R,a=settools(m,d,z['tool'][j])
        mj.mj_fwdPosition(m,d)
        if tools:
            seg=handles(m,d,C,R,a,original=rim=='original')
            counts['scissors']+=1
            for name,key,gap in sample_vis(m,d,seg,spacing*.001):
                descr=name+'/'+key
                if gap<tool_results.get(descr,{}).get('gap_mm',3.):
                    tool_results[descr]=dict(gap_mm=gap,elapsed_s=t)
        if cloth:
            counts['fabric']+=1
            k=j//5
            for side in ('right','left'):
                mesh=None
                if 'refine' in z and z['refine']:
                    from nip_surface import material_mesh
                    mesh=material_mesh(z,k)
                for i,gap,row,col,_,_ in fabric(m,d,z['web'][k],z['rows'][k],z['logkey'][j,2],side,grid,True,mesh):
                    descr=stage(t)+'/'+m.geom(i).name
                    if gap*1000<cloth_results.get(descr,{}).get('gap_mm',2.):
                        cloth_results[descr]=dict(gap_mm=gap*1000,elapsed_s=t,row=row,col=col,from_roll=int(z['rows'][k])-row)
    if not any(counts.values()):
        raise ValueError('No camera or control samples in audit interval')
    return dict(start_s=start,end_s=end,hz=hz,grid=grid,rim=rim,spacing_mm=spacing,samples=counts,
                tool=tool_results,cloth=cloth_results)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path',nargs='?',type=Path,default=Path(__file__).resolve().parents[2]/'outputs/video_retarget/fullbody/main.npz')
    parser.add_argument('--start',type=float,default=0.)
    parser.add_argument('--end',type=float,default=32.)
    parser.add_argument('--hz',type=int,default=25)
    parser.add_argument('--grid',type=int,default=10)
    parser.add_argument('--spacing',type=float,default=.2)
    parser.add_argument('--rim',choices=['original','conformal'],default='conformal')
    parser.add_argument('--no-tools',dest='tools',action='store_false')
    parser.add_argument('--no-cloth',dest='cloth',action='store_false')
    args=vars(parser.parse_args())
    path=args.pop('path')
    with np.load(path,allow_pickle=False) as data:
        z={key:data[key] for key in ['body_q','web','rows','tool','logkey']}
    print(json.dumps(audit(z,**args),indent=2))

