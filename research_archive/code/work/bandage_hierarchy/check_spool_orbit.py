"""Measure material winding on a stationary cylinder under prescribed handle motion."""
import json
import argparse
import xml.etree.ElementTree as ET
import mujoco
import numpy as np
from build_spool_payout import build, OUT, SOURCE

parser = argparse.ArgumentParser()
parser.add_argument('--gravity', action='store_true', help='Horizontal mandrel, gravity along the negative x axis')
parser.add_argument('--release-tail', action='store_true', help='Remove the two start fixtures after the winding motion')
parser.add_argument('--overlap', action='store_true', help='Three drum turns and 1.4 orbital turns for overlap')
parser.add_argument('--clasp', action='store_true', help='Test an ideal clasp on material row 87 under load')
parser.add_argument('--clasp-row', type=int, default=87)
parser.add_argument('--firm-strip', action='store_true', help='Sensitivity test with a lower compliance edge model')
parser.add_argument('--precut', action='store_true', help='Split strip beside the clasp and disconnect the waste strip on release')
parser.add_argument('--pinch-assist', action='store_true', help='Bench-only opposed load on overlapping edges before clasp closure')
parser.add_argument('--withdraw', action='store_true', help='Withdraw the detached roll and evaluate five seconds of free hold')
parser.add_argument('--contact-press', action='store_true', help='Close the overlap by contact with a moving external pad')
parser.add_argument('--guided-pad', action='store_true', help='Align the pad approach with the separation of the two fabric rows')
parser.add_argument('--wuji-index',action='store_true',help='Use an actuated Wuji index on a fixed mounting jig')
parser.add_argument('--staged-index',action='store_true',help='Insert the index mounting jig axially only for clasp closure')
parser.add_argument('--index-depth-mm',type=float,default=0.)
parser.add_argument('--hold-at-overlap',action='store_true',help='Stop orbital feed when both clasp edges enter the approach window')
args = parser.parse_args()
if args.contact_press and (args.pinch_assist or not args.clasp):
    parser.error('Use contact press with clasp and without applied pinch forces')
if args.guided_pad and not args.contact_press:
    parser.error('--guided-pad requires --contact-press')
if args.wuji_index and (args.contact_press or args.pinch_assist or not args.clasp):
    parser.error('The index test requires a clasp and exclusive actuation')
if args.staged_index and not args.wuji_index:
    parser.error('--staged-index requires --wuji-index')
if args.hold_at_overlap and not args.staged_index:
    parser.error('--hold-at-overlap requires --staged-index')
if args.clasp and not (args.overlap and args.release_tail):
    parser.error('--clasp requires --overlap and --release-tail')
if args.precut and not args.clasp:
    parser.error('--precut requires --clasp')
if args.pinch_assist and not args.clasp:
    parser.error('--pinch-assist requires --clasp')
if args.withdraw and not args.precut:
    parser.error('--withdraw requires --precut')

spool = build(world_frame=False, drum_turns=3 if args.overlap else 2).find(".//body[@name='bandage_spool']")
spool.remove(spool.find('freejoint'))
spool.set('pos','0 0 0')
root = ET.Element('mujoco')
ET.SubElement(root,'option',timestep='.001',gravity='-9.81 0 0' if args.gravity else '0 0 0',integrator='implicitfast')
world = ET.SubElement(root,'worldbody')
carrier = ET.SubElement(world,'body',name='carrier',mocap='true')
carrier.append(spool)
points = np.fromstring(spool.find('.//flexcomp').get('point'),sep=' ').reshape(-1,3)
tail = points[-2:].mean(axis=0)
center = tail[:2]+[.049,0.]
if args.wuji_index:
    import copy
    from scipy.spatial.transform import Rotation
    src=ET.parse(SOURCE)
    ET.SubElement(root,'compiler',angle='radian')
    asset=ET.SubElement(root,'asset')
    actuators=ET.SubElement(root,'actuator')
    finger=copy.deepcopy(src.find(".//body[@name='g1_b/wuji_right/r_index_finger_proximal']"))
    finger.set('pos',' '.join(map(str,tail+[-.027+args.index_depth_mm/1000,-.106,0.])))
    basis=np.array([[0.,1.,0.],[0.,0.,-1.],[-1.,0.,0.]])
    finger.set('quat',' '.join(map(str,np.roll(Rotation.from_matrix(basis).as_quat(),1))))
    if args.staged_index:
        mount=ET.SubElement(world,'body',name='finger_mount',mocap='true',pos='0 0 -.15')
        mount.append(finger)
    else:
        world.append(finger)
    meshes=set()
    for body in finger.iter('body'):
        for geom in body.findall('geom'):
            if geom.get('contype')=='0':
                body.remove(geom)
            else:
                geom.attrib.pop('material',None)
                meshes.add(geom.get('mesh'))
    for mesh in src.find('asset'):
        if mesh.get('name') in meshes:
            asset.append(copy.deepcopy(mesh))
    for actuator in src.find('actuator'):
        if actuator.get('name','').startswith('g1_b/wuji_right/r_FFJ'):
            actuators.append(copy.deepcopy(actuator))
if args.contact_press:
    press=ET.SubElement(world,'body',name='overlap_press',mocap='true',
                        pos=f'{tail[0]-.045} {tail[1]} 0')
    ET.SubElement(press,'geom',name='press_pad',type='capsule',fromto='0 0 -.010 0 0 .010',
                  size='.008',friction='.8 .005 .0001')
ET.SubElement(world,'geom',name='mandrel',type='cylinder',
              pos=f'{center[0]} {center[1]} 0',size='.048 .04')
eq = ET.SubElement(root,'equality')
strip = spool.find('.//flexcomp')
if args.firm_strip:
    strip.find('edge').attrib.update(solref='.002 1',solimp='.999 .9999 .0001')
drum = spool.find("body[@name='payout_drum']")
drum.remove(strip)
world.append(strip)
strip.remove(strip.find('pin'))
for vertex in (0,1):
    ET.SubElement(eq,'connect',body1=f'joint_bandage_strip_{vertex}',body2='payout_drum',
                  anchor='0 0 0',solref='.003 1',solimp='.99 .999 .0001')
for vertex in (len(points)-2,len(points)-1):
    ET.SubElement(eq,'connect',body1=f'joint_bandage_strip_{vertex}',anchor='0 0 0',
                  solref='.003 1',solimp='.99 .999 .0001')
clasp_row = args.clasp_row
if not 1 <= clasp_row < len(points)//2:
    parser.error('clasp row outside material')
rest_line = points.reshape(-1,2,3)[::-1].mean(axis=1)
loop_rest = np.linalg.norm(np.diff(rest_line[:clasp_row+1],axis=0),axis=1).sum()
if args.clasp:
    for vertex in (len(points)-2,len(points)-1):
        ET.SubElement(eq,'connect',body1=f'joint_bandage_strip_{vertex}',
                      body2=f'joint_bandage_strip_{vertex-2*clasp_row}',anchor='0 0 0',
                      active='false',solref='.003 1',solimp='.99 .999 .0001')
m = mujoco.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))
if args.precut:
    # Duplicate one material row. Connect both ends during winding, then let
    # the remnant stay on the core when the clasped band separates.
    cut = len(points)//2 - 1 - 89
    if clasp_row >= 89:
        parser.error('Clasp must lie on the retained 89-row length')
    if cut < 1:
        parser.error('Insufficient material before clasp')
    import copy
    remnant = copy.deepcopy(strip)
    remnant.set('name','roll_remnant')
    world.append(remnant)
    for mesh, pts in ((remnant,points[:2*cut+2]),(strip,points[2*cut:])):
        mesh.set('point',' '.join(str(v) for v in pts.flat))
        mesh.set('mass',str(float(strip.get('mass'))*(len(pts)-2)/(len(points)-2)))
        mesh.set('element',' '.join(str(v) for i in range(len(pts)//2-1)
                 for v in (2*i,2*i+1,2*i+2,2*i+1,2*i+3,2*i+2)))
    for link in eq:
        for attr in ('body1','body2'):
            name = link.get(attr,'')
            if name.startswith('joint_bandage_strip_'):
                idx = int(name.rsplit('_',1)[1])
                link.set(attr,f'roll_remnant_{idx}' if idx<2*cut else f'joint_bandage_strip_{idx-2*cut}')
    for side in (0,1):
        ET.SubElement(eq,'connect',body1=f'joint_bandage_strip_{side}',body2=f'roll_remnant_{2*cut+side}',
                      anchor='0 0 0',solref='.003 1',solimp='.99 .999 .0001')
    m = mujoco.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))
flex_id=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_FLEX,'joint_bandage_strip')
fabric=slice(m.flex_vertadr[flex_id],m.flex_vertadr[flex_id]+m.flex_vertnum[flex_id])
if args.clasp:
    m.eq_data[4:6,:6] = 0.  # Capture the vertex centres when the overlap reaches them.
d = mujoco.MjData(m)
samples = []
engaged = None
hold_gap = 0.
press_start = None
orbit_stop = None
closest_clasp_gap = np.inf
closest_clasp_delta = None
peak_press_n = 0.
press_contact_samples = 0
if args.contact_press:
    pad_id=m.geom('press_pad').id
    pad_mocap=m.body_mocapid[m.body('overlap_press').id]
hold_winding_error = 0.
for step in range(8000 if args.withdraw else 3500 if args.release_tail else 3000):
    if args.wuji_index:
        if args.staged_index:
            travel=np.clip((step-1400)/180.,0.,1.)*np.clip((2200-step)/180.,0.,1.)
            d.mocap_pos[m.body_mocapid[m.body('finger_mount').id],2]=-.15*(1-travel**2*(3-2*travel))
        ramp=np.clip((step-1490)/120.,0.,1.)*np.clip((2200-step)/120.,0.,1.)
        d.ctrl[:]=ramp*np.array([.19,0.,.15,.09])
    if args.pinch_assist:
        d.xfrc_applied[:] = 0.
    if args.clasp and engaged is None and 1500 <= step < 2500:
        rows = d.flexvert_xpos[fabric].reshape(-1,2,3)[::-1]
        delta = rows[:clasp_row+1].mean(axis=1)[:,:2]-center
        arc = np.unwrap(np.arctan2(delta[:,1],delta[:,0]))
        if arc[-1]-arc[0]>1.9*np.pi:
            edge_delta=rows[clasp_row]-rows[0]
            gap=float(np.linalg.norm(edge_delta,axis=1).max())
            if gap<closest_clasp_gap:
                closest_clasp_gap=gap
                closest_clasp_delta=edge_delta.copy()
            if args.hold_at_overlap and orbit_stop is None and gap<=.014:
                orbit_stop=step
        if args.contact_press and press_start is None and arc[-1]-arc[0]>1.9*np.pi and np.linalg.norm(rows[0]-rows[clasp_row],axis=1).max()<.014:
            press_start=step
        if args.pinch_assist and arc[-1]-arc[0] > 1.9*np.pi:
            diff = rows[0]-rows[clasp_row]
            if np.linalg.norm(diff,axis=1).max() <= .014:
                bodies=m.flex_vertbodyid[fabric].reshape(-1,2)[::-1]
                for side in (0,1):
                    force=diff[side]*min(80.,.4/max(np.linalg.norm(diff[side]),1.e-9))
                    d.xfrc_applied[bodies[clasp_row,side],:3] = force
                    d.xfrc_applied[bodies[0,side],:3] = -force
        if arc[-1]-arc[0] > 1.9*np.pi and np.linalg.norm(rows[0]-rows[clasp_row],axis=1).max() <= .003:
            d.eq_active[4:6] = 1
            engaged = float(d.time)
    if args.release_tail and step == 2500:
        d.eq_active[2:4] = 0
        if args.clasp:
            if args.precut:
                d.eq_active[6:8] = 0
            else:
                d.eq_active[:2] = 0
    u = min((orbit_stop if orbit_stop is not None else step)/2500.,1.)
    angle = 2*np.pi*u*u*(3-2*u)*(1.4 if args.overlap else 1.)
    rot = np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    d.mocap_pos[0,:2] = center - rot@center
    if args.withdraw and step>=2500:
        progress=min((step-2500)/500.,1.)
        d.mocap_pos[0,:2] -= .20*(rot@center)/np.linalg.norm(center)*progress**2*(3-2*progress)
    mujoco.mj_step(m,d)
    if args.wuji_index:
        normal=0.
        for ci,c in enumerate(d.contact):
            if flex_id in c.flex and any(g>=0 and m.body(m.geom_bodyid[g]).name.startswith('g1_b/wuji_right/') for g in c.geom):
                wrench=np.zeros(6)
                mujoco.mj_contactForce(m,d,ci,wrench)
                normal+=wrench[0]
        peak_press_n=max(peak_press_n,normal)
        press_contact_samples+=int(normal>.01)
    if args.contact_press and press_start is not None:
        u_press=np.clip((step-press_start)/100.,0.,1.) if step<2200 else np.clip((2400-step)/200.,0.,1.)
        d.mocap_pos[pad_mocap,0]=tail[0]-.045+.035*u_press*u_press*(3-2*u_press)
        if args.guided_pad:
            if step == press_start:
                pad_pos=np.array([tail[0]-.045,tail[1],0.])
            rows=d.flexvert_xpos[fabric].reshape(-1,2,3)[::-1]
            anchor=rows[0].mean(axis=0)
            delta=rows[clasp_row].mean(axis=0)-anchor
            if engaged is None and step<2200:
                direction=delta/max(np.linalg.norm(delta),1.e-9)
                goal=anchor+.009*direction
            else:
                goal=tail+[-.045,0.,0.]
            move=goal-pad_pos
            pad_pos+=move*min(1.,.00035/max(np.linalg.norm(move),1.e-9))
            d.mocap_pos[pad_mocap]=pad_pos
        pad_force=0.
        for ci,c in enumerate(d.contact):
            if pad_id in c.geom and flex_id in c.flex:
                wrench=np.zeros(6)
                mujoco.mj_contactForce(m,d,ci,wrench)
                pad_force+=max(0.,wrench[0])
        peak_press_n=max(peak_press_n,pad_force)
        press_contact_samples+=int(pad_force>.01)
    if args.withdraw and step>=3000:
        loop=d.flexvert_xpos[fabric].reshape(-1,2,3)[::-1][:clasp_row+1].mean(axis=1)
        delta=loop[:,:2]-center
        hold_gap=max(hold_gap,float(np.max(np.abs(np.linalg.norm(delta,axis=1)-.048))))
        theta=np.unwrap(np.arctan2(delta[:,1],delta[:,0]))
        hold_winding_error=max(hold_winding_error,abs((theta[-1]-theta[0])/(2*np.pi)-1))
    if (step+1)%250 == 0:
        line = d.flexvert_xpos[fabric].reshape(-1,2,3).mean(axis=1)[::-1]
        delta = line[:,:2]-center
        radii = np.linalg.norm(delta,axis=1)
        off = np.flatnonzero((radii > .053)|(radii < .045)|(abs(line[:,2])>.04))
        count = int(off[0]) if len(off) else len(line)
        theta = np.unwrap(np.arctan2(delta[:count,1],delta[:count,0]))
        turns = float((theta[-1]-theta[0])/(2*np.pi)) if count>1 else 0.
        cloth = d.flexvert_xpos[fabric].reshape(-1,2,3)[::-1]
        seam_distances = np.linalg.norm(cloth[48:]-cloth[0],axis=2).max(axis=1)
        loop_angle = np.unwrap(np.arctan2(delta[:clasp_row+1,1],delta[:clasp_row+1,0]))
        samples.append(dict(time_s=float(d.time), contiguous_turns=turns, contiguous_rows=count,
                            loop_winding_turns=float((loop_angle[-1]-loop_angle[0])/(2*np.pi)),
                            loop_max_radial_gap_mm=float((radii[:clasp_row+1].max()-.048)*1000),
                            loop_max_axial_mm=float(abs(line[:clasp_row+1,2]).max()*1000),
                            nearest_remote_row=int(np.argmin(seam_distances))+48,
                            overlap_gap_mm=float(seam_distances.min()*1000),
                            tail_error_mm=float(1000*np.linalg.norm(line[0]-tail))))
        if args.wuji_index:
            samples[-1]['tip_minus_tail_mm']=(1000*(d.site('g1_b/wuji_right/r_index_finger_tip').xpos-cloth[0].mean(axis=0))).tolist()
            samples[-1]['actual_index_angles_rad']=[float(d.joint(m.joint(m.actuator_trnid[i,0]).name).qpos[0]) for i in range(4)]
report=dict(scope='World-frame cloth, prescribed circular handle motion, mandrel bench',
            loop_rest_length_m=float(loop_rest), nominal_contact_circumference_m=float(2*np.pi*.049),
            ideal_clasp_engaged_s=engaged, final_constraints_active=d.eq_active.tolist(),
            gravity_m_s2=m.opt.gravity.tolist(), tail_release_s=2.5 if args.release_tail else None,
            samples=samples,warnings=d.warning.number.tolist())
suffix = ('_gravity' if args.gravity else '') + ('_release' if args.release_tail else '') + ('_overlap' if args.overlap else '')
suffix += '_clasp' if args.clasp else ''
suffix += f'_row{clasp_row}_fit' if args.clasp else ''
suffix += '_firm' if args.firm_strip else ''
suffix += '_precut' if args.precut else ''
suffix += '_pinch' if args.pinch_assist else ''
if args.wuji_index:
    suffix += '_wujiindex'
    if args.hold_at_overlap:
        suffix += '_hold'
        report['feed_stop_s']=None if orbit_stop is None else orbit_stop*.001
    report['closest_clasp_edge_delta_mm']=None if closest_clasp_delta is None else (1000*closest_clasp_delta).tolist()
    suffix += '_staged' if args.staged_index else ''
    if args.index_depth_mm:
        suffix += f'_depth{args.index_depth_mm:g}'
    report.update(peak_finger_fabric_force_n=peak_press_n,finger_loaded_samples=press_contact_samples)
if args.contact_press:
    suffix += '_contactpress'
    suffix += '_guided' if args.guided_pad else ''
    report.update(press_start_s=None if press_start is None else press_start*.001,
                  peak_pad_fabric_force_n=peak_press_n,pad_loaded_samples=press_contact_samples)
if args.withdraw:
    suffix += '_withdraw'
    report.update(free_hold_duration_s=5.,free_hold_max_abs_radial_gap_mm=hold_gap*1000,
                  free_hold_max_winding_error_turns=hold_winding_error)
(OUT/f'spool_orbit_world_frame{suffix}_bench.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report))
