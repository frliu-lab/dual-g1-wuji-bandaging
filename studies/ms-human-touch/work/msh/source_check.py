"""Verify pinned MS-Human XML and run a zero-input MuJoCo smoke test.

Run with the project's Python interpreter. A missing checkout is created
at the pinned revision. Existing repositories are read only. The models
compile from a verified in-memory XML, mesh and texture dependency set.
"""
import hashlib
import json
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'work' / 'MS-Human-700'
RESULT = ROOT / 'outputs' / 'msh' / 'source_check.json'
REMOTE = 'https://github.com/LNSGroup/MS-Human-700.git'
REVISION = '2d686957aefd5739cf4d2859a6acfd94c8f84400'
ASSETS_SHA256 = '9a69c20db0cb57c107f1a06eef232d6f6bdee7ff03f8978307eee2ee6e9889bd'
MODELS = {
    'primary': ('MS-Human-700.xml',
                '755124766e0e4ed9ddac60c8c4f505f94a6adaa2d51665108eee0cb1f677681d',
                (85, 85, 85, 700, 700, 700, 81, 349, 42, 10, 0, 0, 0, 0, 1, 189)),
    'manipulation': ('MS-Human-700-Manipulation.xml',
                     'ec6685d42071d5809ef78c3d111f35810416e384ebbea2989c173e7ca1a60efb',
                     (48, 48, 48, 81, 81, 740, 130, 336, 14, 15, 0, 0, 0, 0, 1, 189)),
}
FIELDS = ('nq', 'nv', 'njnt', 'nu', 'na', 'ntendon', 'nbody', 'ngeom', 'neq', 'nexclude',
          'npair', 'nsensor', 'nsensordata', 'nplugin', 'nkey', 'nmesh')


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def git(*args):
    return subprocess.check_output(['git', '-C', str(SOURCE), *args]).decode().strip()


def checkout():
    if not SOURCE.exists():
        subprocess.run(['git', 'clone', '--no-checkout', '--filter=blob:none',
                        REMOTE, str(SOURCE)], check=True)
        git('sparse-checkout', 'set', '--no-cone', '*.xml', '*.obj', '*.stl',
            '/Asset/marble.png', '/LICENSE', '/README.md')
        git('-c', 'core.autocrlf=false', 'checkout', '--detach', REVISION)
    require((SOURCE/'.git').exists() and git('rev-parse', 'HEAD') == REVISION,
            'Expected the pinned MS-Human-700 checkout. Existing files left untouched.')
    names = git('ls-tree', '-r', '--name-only', REVISION).splitlines()
    assets = {}
    for name in names:
        if not (name.endswith(('.xml', '.obj', '.stl')) or name == 'Asset/marble.png'):
            continue
        path = SOURCE / name
        require(path.resolve().is_relative_to(SOURCE.resolve()), 'Asset outside checkout')
        content = path.read_bytes()
        if name.endswith(('.xml', '.obj')):
            content = content.replace(b'\r\n', b'\n')
        assets[name] = content
    require(digest(assets) == ASSETS_SHA256, 'Unverified XML or geometry asset')
    return assets


def digest(assets):
    h = hashlib.sha256()
    for name, content in sorted(assets.items()):
        h.update(name.encode() + b'\0' + hashlib.sha256(content).digest())
    return h.hexdigest()


def closure(assets, entry):
    # Only send assets reachable from this entry to the MuJoCo VFS.
    # Unrelated variants use identical filenames in different directories.
    subset, stack = {}, [entry]
    while stack:
        name = stack.pop()
        if name in subset:
            continue
        require(name in assets, 'Missing dependency in pinned model manifest')
        subset[name] = assets[name]
        if name.endswith('.xml'):
            for node in ET.fromstring(subset[name]).iter():
                require(node.tag not in ('plugin', 'extension'), 'Unexpected plugin')
                if 'file' in node.attrib:
                    stack.append(node.attrib['file'])
    return subset


def hand(m, variant, side):
    suffix = '_'+side if variant == 'primary' or side == 'l' else ''
    wrist = m.body('proximal_row'+suffix).id
    palm = m.body(('hand' if variant == 'primary' else 'capitate')+suffix).id
    require(m.body_parentid[palm] == wrist, 'Unexpected hand hierarchy')
    bodies = {palm}
    for i, parent in enumerate(m.body_parentid):
        if parent in bodies:
            bodies.add(i)
    digit_ids = np.flatnonzero(np.isin(m.jnt_bodyid, list(bodies-{palm})))
    wrist_ids = np.flatnonzero(np.isin(m.jnt_bodyid, [wrist, palm]))
    geoms = np.flatnonzero(np.isin(m.geom_bodyid, list(bodies)))
    enabled = [int(i) for i in geoms if m.geom_contype[i] or m.geom_conaffinity[i]]

    def coordinates(ids):
        require(np.all(m.jnt_type[ids] == mj.mjtJoint.mjJNT_HINGE), 'Expected hinges')
        constraints = {}
        for j in np.flatnonzero((m.eq_type == mj.mjtEq.mjEQ_JOINT) & m.eq_active0):
            lhs, rhs = m.eq_obj1id[j], m.eq_obj2id[j]
            if lhs in ids:
                require(rhs in ids and lhs != rhs, 'Unexpected cross-group coupling')
                constraints[m.joint(lhs).name] = m.joint(rhs).name
        return dict(hinges=len(ids), names=[m.joint(i).name for i in ids],
                    joint_equalities=constraints, uncoupled_count=len(ids)-len(constraints))

    return dict(digits=coordinates(digit_ids), wrist=coordinates(wrist_ids),
                hand_geoms=len(geoms), contact_mask_enabled_count=len(enabled),
                contact_mask_enabled=[m.geom(i).name for i in enabled]), set(enabled)


def smoke(m, hand_ids, steps=10):
    d = mj.MjData(m)
    mj.mj_resetDataKeyframe(m, d, 0)
    mj.mj_forward(m, d)
    initial = d.qpos.copy()
    counts, contacts = [], set()
    for tick in range(steps+1):
        if tick:
            mj.mj_step(m, d)
        require(abs(d.time-tick*m.opt.timestep) < 1e-12, 'Clock reset or skipped step')
        require(not any(np.any(a) for a in (d.ctrl, d.qfrc_applied, d.xfrc_applied)),
                'Nonzero control or external load')
        require(not d.warning.number.any(), 'MuJoCo warning during integration')
        for a in (d.qpos, d.qvel, d.qacc, d.act, d.xpos, d.actuator_force, d.efc_force):
            require(np.isfinite(a).all(), 'Non-finite state')
        counts.append(int(d.ncon))
        for j, c in enumerate(d.contact):
            if c.efc_address < 0:
                continue
            wrench = np.empty(6)
            mj.mj_contactForce(m, d, j, wrench)
            require(np.isfinite(wrench).all(), 'Non-finite contact wrench')
            for a, b in [(c.geom1, c.geom2), (c.geom2, c.geom1)]:
                if a in hand_ids and wrench[0] > 0:
                    contacts.add((m.geom(a).name, m.geom(b).name))
    require(np.any(d.qpos != initial), 'No integrated state change')
    return dict(initial_keyframe=0, steps=steps, dt_s=float(m.opt.timestep),
                elapsed_s=round(float(d.time), 12), zero_input=True,
                finite=True, warnings=0, qpos_changed=True,
                contact_count_range=[min(counts), max(counts)],
                observed_positive_hand_contact_pairs=sorted(contacts))


def check(assets, variant):
    entry, expected_hash, expected_dims = MODELS[variant]
    parts = closure(assets, entry)
    sha = hashlib.sha256(parts[entry]).hexdigest()
    require(sha == expected_hash, 'Unexpected model XML')
    m = mj.MjModel.from_xml_string(parts[entry].decode(),
                                  assets={k:v for k,v in parts.items() if k != entry})
    dims = {field:int(getattr(m, field)) for field in FIELDS}
    require(tuple(dims.values()) == expected_dims, 'Unexpected dimensions: '+str(dims))
    require(np.all(m.actuator_dyntype == mj.mjtDyn.mjDYN_MUSCLE), 'Non-muscle actuator')
    right, r = hand(m, variant, 'r')
    left, l = hand(m, variant, 'l')
    expected = (0, 0, 0) if variant == 'primary' else (22, 21, 19)
    require((right['digits']['hinges'],right['digits']['uncoupled_count'],len(r)) == expected
            and not l and not left['digits']['hinges'], 'Unexpected hand mechanism')
    bottle = 0 if variant == 'primary' else int(m.body('waterbottle').jntnum[0])
    require(bottle == (0 if variant == 'primary' else 6), 'Unexpected bottle joint count')
    return dict(entry=entry, xml_sha256=sha, dependency_count_including_xml=len(parts),
                dependency_sha256=digest(parts), dimensions=dims, muscle_actuators=m.nu,
                human_joint_coordinates=m.njnt-bottle, bottle_joint_coordinates=bottle,
                pelvis_joint_coordinates=int(m.body('pelvis').jntnum[0]),
                native_sensors=[m.sensor(i).name for i in range(m.nsensor)],
                right=right, left=left, smoke=smoke(m, r|l))


def main():
    assets = checkout()
    result = dict(repository=REMOTE, commit=REVISION, mujoco=mj.__version__,
                  manifest_sha256=digest(assets), manifest_files=len(assets),
                  hash_method='SHA256 of sorted UTF-8 path + NUL + raw SHA256(content) records. '
                              'XML and OBJ use LF line endings.',
                  models={variant:check(assets,variant) for variant in MODELS},
                  notes=['Body count includes world. Joint coordinates precede equality constraints.',
                         'Uncoupled count subtracts dependent hinges in active joint equalities.',
                         'Collision masks allow potential contacts. Solved contact wrenches are '
                         'simulated signals. Neither source model defines native tactile sensors.',
                         'Zero-input integration checks numerical execution only. '
                         'Balance, grasp stability and hardware validation are outside this test.'])
    RESULT.parent.mkdir(exist_ok=True, parents=True)
    RESULT.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n', encoding='utf-8', newline='\n')
    print('Verified', REVISION, 'MuJoCo', mj.__version__)
    for name, info in result['models'].items():
        print(name, info['dimensions'], info['smoke'])


if __name__ == '__main__':
    main()
