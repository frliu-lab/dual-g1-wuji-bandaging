"""Measure material winding on a stationary cylinder under prescribed handle motion."""
import json
import argparse
from pathlib import Path
import xml.etree.ElementTree as ET
import mujoco
import numpy as np
from build_spool_payout import build, split_strip, OUT, SOURCE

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
parser.add_argument('--loaded-index-clasp',action='store_true',help='Require simultaneous fabric contact by the Wuji finger before clasp engagement')
parser.add_argument('--index-shift-ms',type=int,default=0)
parser.add_argument('--press-after-feed',action='store_true',help='Insert the staged digit after detecting clasp overlap')
parser.add_argument('--track-tab',action='store_true',help='Servo the index jig toward the clasp and count only contact near the clasp')
parser.add_argument('--radial-press',action='store_true',help='Approach from outside the winding surface along its normal')
parser.add_argument('--brake-window-mm',type=float,default=14.,help='Distance to begin holding the roll while the digit closes the remaining gap')
parser.add_argument('--orbit-trace',type=Path,help='Transfer measured angle, radial excursion and axial excursion from a dual-G1 swept trajectory')
parser.add_argument('--two-digit',action='store_true',help='Use the measured Wuji index and middle finger mounting transform to press across the tab')
parser.add_argument('--align-feed',action='store_true',help='Adjust roll phase and axial position from the two measured tab edges')
parser.add_argument('--repress',action='store_true',help='Reacquire the seam for a second press after the initial digit withdrawal')
parser.add_argument('--surface-press', action='store_true', help='Guide the distal collision surface to the separated edge during the second press')
parser.add_argument('--intercept-mm',type=float,help='Begin surface interception when both incoming edges first enter this radius')
parser.add_argument('--stage-edge',action='store_true',help='Preposition the distal pad just beyond the band width before seam arrival')
parser.add_argument('--predict-feed',action='store_true',help='Coordinate roll feed and distal press with short contact-dynamics rollouts on the mandrel')
parser.add_argument('--predict-pad',action='store_true',help='Include finger-mount corrections and measured local contact in feed prediction')
parser.add_argument('--snap',action='store_true',help='Use the cloth-mounted physical snap and measure its capture after index pressure')
parser.add_argument('--snap-feed',type=int,choices=(-1,1),help='Align the actual head and socket by axial feed and roll phase near the end of winding')
parser.add_argument('--backing-window',action='store_true',help='Wind the cutout-backed mechanical snap used in the prewrapped test')
parser.add_argument('--landing-guide',type=int,choices=(-1,1),help='Guide axial feed from the last band row already laid against the mandrel')
parser.add_argument('--snap-profile',type=float,default=1.)
parser.add_argument('--band-prestrain',type=float,default=0.)
args = parser.parse_args()
if args.landing_guide and not args.snap_feed: parser.error('Landing feedback requires snap feed')
if args.snap_profile!=1. and not (args.backing_window and .25<=args.snap_profile<=1.):
    parser.error('Thin snaps need cutout backing and a profile in the range .25–1')
if args.backing_window and not args.snap: parser.error('Backing windows require the mechanical snap')
if args.snap_feed and not args.snap:
    parser.error('Hardware alignment requires the cloth-mounted snap')
if args.snap and not (args.surface_press and args.precut and args.withdraw):
    parser.error('Physical snap needs a cuttable strip, surface pressing and withdrawal')
if args.predict_pad and not args.predict_feed:
    parser.error('Pad prediction requires predictive feed')
if args.predict_feed and not (args.surface_press and args.withdraw and not args.orbit_trace):
    parser.error('Predictive feed requires independent staged surface press and withdrawal')
if args.stage_edge and not args.intercept_mm:
    parser.error('Edge staging needs an interception window')
if args.intercept_mm is not None and not (args.surface_press and 3<args.intercept_mm<=40):
    parser.error('Interception requires surface pressing and a 3–40 mm acquisition window')
if args.surface_press and not args.repress:
    parser.error('Surface tracking needs a second press')
if args.track_tab and not args.press_after_feed:
    parser.error('Tracking requires feedback insertion')
if args.radial_press and not args.track_tab:
    parser.error('Radial pressing requires tab tracking')
if args.two_digit and not args.staged_index:
    parser.error('Two-digit pressing requires the staged mounting jig')
if args.align_feed and (not args.track_tab or args.orbit_trace):
    parser.error('Feedback roll alignment requires tab tracking on the independent mandrel bench')
if args.repress and not (args.loaded_index_clasp and args.hold_at_overlap):
    parser.error('A second press requires a staged digit and load-triggered clasp')
if args.press_after_feed and not (args.loaded_index_clasp and args.hold_at_overlap):
    parser.error('Feedback insertion requires loaded clasp and feed hold')
if (args.loaded_index_clasp or args.index_shift_ms) and not args.wuji_index:
    parser.error('Index timing and loaded closure require the Wuji digit')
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
    index_position=np.fromstring(finger.get('pos'),sep=' ')
    index_rotation=Rotation.from_quat(np.roll(np.fromstring(finger.get('quat'),sep=' '),-1))
    finger.set('pos',' '.join(map(str,tail+[-.027+args.index_depth_mm/1000,-.106,0.])))
    basis=np.array([[0.,1.,0.],[0.,0.,-1.],[-1.,0.,0.]])
    finger.set('quat',' '.join(map(str,np.roll(Rotation.from_matrix(basis).as_quat(),1))))
    if args.staged_index:
        mount=ET.SubElement(world,'body',name='finger_mount',mocap='true',pos='0 0 -.15')
        mount.append(finger)
    else:
        world.append(finger)
    meshes=set()
    digits=[finger]
    if args.two_digit:
        middle=copy.deepcopy(src.find(".//body[@name='g1_b/wuji_right/r_middle_finger_proximal']"))
        palm_rotation=Rotation.from_matrix(basis)*index_rotation.inv()
        middle_delta=palm_rotation.apply(np.fromstring(middle.get('pos'),sep=' ')-index_position)
        base=np.fromstring(finger.get('pos'),sep=' ')
        base[2]-=.5*middle_delta[2]
        finger.set('pos',' '.join(map(str,base)))
        middle.set('pos',' '.join(map(str,base+middle_delta)))
        middle_rotation=palm_rotation*Rotation.from_quat(np.roll(np.fromstring(middle.get('quat'),sep=' '),-1))
        middle.set('quat',' '.join(map(str,np.roll(middle_rotation.as_quat(),1))))
        mount.append(middle)
        digits.append(middle)
    for body in (body for digit in digits for body in digit.iter('body')):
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
        if actuator.get('name','').startswith('g1_b/wuji_right/r_FFJ') or (
                args.two_digit and actuator.get('joint','').startswith('g1_b/wuji_right/r_middle_finger_')):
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
if args.precut:
    if clasp_row >= 89:
        parser.error('Clasp must lie on the retained 89-row length')
    split_strip(root,strip,points,89)
if args.snap:
    from check_snap_coupon import attach_snap_to_strip
    attach_snap_to_strip(root,np.fromstring(strip.get('point'),sep=' ').reshape(-1,3),clasp_row,np.r_[tail[:2]-center,0.],profile=args.snap_profile)
    if args.backing_window:
        from check_snap_coupon import cut_backing_windows
        vertex_names=cut_backing_windows(root,strip,clasp_row)
m = mujoco.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))
if args.band_prestrain:
    from check_snap_coupon import set_band_rest_strain
    set_band_rest_strain(m,args.band_prestrain)
if args.backing_window:
    cloth_ids={mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_FLEX,f"snap_span_{k}") for k in range(2)}
    vertex_bodies=np.array([[m.body(n).id for n in pair] for pair in vertex_names])
    def read_rows(data):
        return data.xpos[vertex_bodies]
else:
    flex_id=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_FLEX,'joint_bandage_strip')
    cloth_ids={flex_id}
    fabric=slice(m.flex_vertadr[flex_id],m.flex_vertadr[flex_id]+m.flex_vertnum[flex_id])
    def read_rows(data):
        return data.flexvert_xpos[fabric].reshape(-1,2,3)[::-1]
if args.clasp:
    m.eq_data[4:6,:6] = 0.  # Capture the vertex centres when the overlap reaches them.
d = mujoco.MjData(m)
samples = []
engaged = None
hold_gap = 0.
press_start = None
orbit_stop = None
index_approach = None
alignment_angle=None
alignment_height=0.
closest_clasp_gap = np.inf
closest_clasp_delta = None
closest_info = None
normal=0.
peak_press_n = 0.
press_contact_samples = 0
if args.contact_press:
    pad_id=m.geom('press_pad').id
    pad_mocap=m.body_mocapid[m.body('overlap_press').id]
hold_winding_error = 0.
release_step=4000 if args.repress else 2500
second_press=None
snap_closest=None
snap_button_force=0.
snap_armed=False
snap_hold_steps=0
snap_peak_force=0.
snap_phase_trim=0.
snap_height_trim=0.
snap_tracking=False
landing_trace=[]
feed_offset=np.zeros(3)
feed_velocity=np.zeros(3)
feed_trace=[]
finger_offset=np.zeros(3)
finger_velocity=np.zeros(3)
if args.surface_press:
    distal=m.body('g1_b/wuji_right/r_index_finger_distal').id
    mesh_geom=next(g for g in range(m.ngeom) if m.geom_bodyid[g]==distal and m.geom_contype[g])
    mesh=m.geom_dataid[mesh_geom]
    surface=m.mesh_vert[m.mesh_vertadr[mesh]:m.mesh_vertadr[mesh]+m.mesh_vertnum[mesh]]
    press_bias=0.
if args.orbit_trace:
    trace=json.loads(args.orbit_trace.read_text())['interpolation_samples']
    angles=np.unwrap([r['spool_angle'] for r in trace])
    angles-=angles[0]
    radius=.001*np.asarray([r['radial_mm'] for r in trace])
    axial=.001*np.asarray([r['axial_error_mm'] for r in trace])
    trace_progress=np.linspace(0,1,len(trace))
for step in range(release_step+5500 if args.withdraw else release_step+1000 if args.release_tail else 3000):
    if args.predict_pad:
        mount_id=m.body_mocapid[m.body('finger_mount').id]
        d.mocap_pos[mount_id]-=finger_offset
    if args.wuji_index:
        phase=step-args.index_shift_ms
        if args.press_after_feed:
            if args.track_tab and index_approach is None and step>1000:
                strip_line=read_rows(d)[:clasp_row+1].mean(axis=1)[:,:2]-center
                winding=np.unwrap(np.arctan2(strip_line[:,1],strip_line[:,0]))
                if winding[-1]-winding[0]>1.7*np.pi:
                    index_approach=step
            trigger=index_approach if args.track_tab else orbit_stop
            phase=0 if trigger is None else step-trigger+1400
        retract=2200 if not args.press_after_feed else phase+max(0,2500-step)
        if args.staged_index:
            travel=np.clip((phase-1400)/180.,0.,1.)*np.clip((retract-phase)/180.,0.,1.)
            d.mocap_pos[m.body_mocapid[m.body('finger_mount').id],2]=-.15*(1-travel**2*(3-2*travel))
            if args.radial_press:
                jig=d.mocap_pos[m.body_mocapid[m.body('finger_mount').id]]
                jig[2]=0.
                if index_approach is None:
                    jig[0]=-.065
            if args.track_tab and index_approach is not None and engaged is None and step<2450:
                rows=read_rows(d)
                anchor=rows[0].mean(axis=0)
                target=rows[clasp_row].mean(axis=0)
                outward=target[:2]-center
                outward/=max(np.linalg.norm(outward),1.e-9)
                goal=.5*(anchor[:2]+target[:2])+.004*outward
                error=goal-d.site('g1_b/wuji_right/r_index_finger_tip').xpos[:2]
                jig=d.mocap_pos[m.body_mocapid[m.body('finger_mount').id]]
                limit=.070 if args.radial_press else .055
                jig[:2]=np.clip(jig[:2]+error*min(.04,.00025/max(np.linalg.norm(error),1.e-9)),-limit,limit)
            if args.radial_press and (engaged is not None or step>=2450):
                jig[0]=max(-.070,jig[0]-.00035)
        ramp=np.clip((phase-1490)/120.,0.,1.)*np.clip((retract-phase)/120.,0.,1.)
        d.ctrl[:]=ramp*np.tile([.19,0.,.15,.09],len(d.ctrl)//4)
        if args.stage_edge and step>=950 and second_press is None:
            jig=d.mocap_pos[m.body_mocapid[m.body('finger_mount').id]]
            if step==950:
                edge_mount=jig.copy()
            rows=read_rows(d)
            edge=rows[0].mean(axis=0)
            direction=edge[:2]-center
            direction/=max(np.linalg.norm(direction),1.e-9)
            goal=edge+np.r_[.010*direction,-.015]
            vertices=d.geom_xpos[mesh_geom]+surface@d.geom_xmat[mesh_geom].reshape(3,3).T
            error=goal-vertices[np.argmin(np.linalg.norm(vertices-goal,axis=1))]
            edge_mount+=error*min(.12,.00035/max(np.linalg.norm(error),1.e-9))
            jig[:]=np.clip(edge_mount,[-.070,-.070,-.17],[.070,.070,.035])
            d.ctrl[:]=np.tile([.12,0.,.10,.06],len(d.ctrl)//4)
        if args.repress and step>=(1200 if args.snap_feed else (1500 if args.intercept_mm else 2180)):
            jig=d.mocap_pos[m.body_mocapid[m.body('finger_mount').id]]
            rows=read_rows(d)
            anchor=rows[0].mean(axis=0)
            tab=rows[clasp_row].mean(axis=0)
            if second_press is None:
                approach=args.snap_feed and snap_tracking and np.linalg.norm(d.geom('snap_head').xpos-d.body('snap_socket').xpos)<.045
                if approach or np.linalg.norm(rows[0]-rows[clasp_row],axis=1).max()<.001*(args.intercept_mm or 8):
                    second_press=step
                    mount_cmd=jig.copy()
            if second_press is not None:
                direction=anchor[:2]-center
                direction/=np.linalg.norm(direction)
                elapsed=(step-second_press)*.001
                goal=.5*(anchor+tab)
                goal[:2]+=direction*(.015 if elapsed<.40 else .002)
                if engaged is not None or step>=release_step-100:
                    goal[2]-=.15
                tip=d.site('g1_b/wuji_right/r_index_finger_tip').xpos
                if args.surface_press and engaged is None and step<release_step-100:
                    edges=rows[clasp_row]-rows[0]
                    far=int(np.argmax(np.linalg.norm(edges,axis=1)))
                    target=.75*tab+.25*rows[clasp_row,far]
                    vertices=d.geom_xpos[mesh_geom]+surface@d.geom_xmat[mesh_geom].reshape(3,3).T
                    tip=vertices[np.argmin(np.linalg.norm(vertices-target,axis=1))]
                    radial=np.r_[direction,0.]
                    press_bias=np.clip(press_bias+.00008*(.12-normal),-.001,.003)
                    goal=target+radial*(.004 if elapsed<.18 else -press_bias)
                    if args.snap:
                        socket=d.body('snap_socket')
                        normal_axis=socket.xmat.reshape(3,3)[:,2]
                        button=d.geom('snap_button').xpos
                        goal=button+(.004 if elapsed<.18 else -.001)*normal_axis
                        if args.snap_feed:
                            delta=socket.xpos+.006*normal_axis-d.geom('snap_head').xpos
                            tangent=delta-normal_axis*(delta@normal_axis)
                            goal=button+(.006 if np.linalg.norm(tangent)>.004 else -.001)*normal_axis
                            goal+=tangent*min(.4,.002/max(np.linalg.norm(tangent),1.e-9))
                        tip=vertices[np.argmin(np.linalg.norm(vertices-button,axis=1))]
                error=goal-tip
                mount_cmd+=error*min(.05,.00035/max(np.linalg.norm(error),1.e-9))
                jig[:]=np.clip(mount_cmd,[-.055,-.055,-.17],[.055,.055,.035])
                d.ctrl[:]=np.tile([.12,0.,.10,.06],len(d.ctrl)//4)
    if args.pinch_assist:
        d.xfrc_applied[:] = 0.
    if args.clasp and engaged is None and 1500 <= step < release_step:
        rows = read_rows(d)
        delta = rows[:clasp_row+1].mean(axis=1)[:,:2]-center
        arc = np.unwrap(np.arctan2(delta[:,1],delta[:,0]))
        if arc[-1]-arc[0]>1.9*np.pi:
            edge_delta=rows[clasp_row]-rows[0]
            gap=float(np.linalg.norm(edge_delta,axis=1).max())
            if gap<closest_clasp_gap:
                closest_clasp_gap=gap
                closest_clasp_delta=edge_delta.copy()
                closest_info=dict(time_s=float(d.time),finger_normal_n=float(normal),gap_mm=1000*gap)
            if args.hold_at_overlap and orbit_stop is None and gap<=.001*args.brake_window_mm:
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
        if (not args.snap and arc[-1]-arc[0] > 1.9*np.pi and np.linalg.norm(rows[0]-rows[clasp_row],axis=1).max() <= .003
            and (not args.loaded_index_clasp or normal>.01)):
            d.eq_active[4:6] = 1
            engaged = float(d.time)
    if args.release_tail and step == release_step:
        d.eq_active[2:4] = 0
        if args.clasp:
            if args.precut:
                d.eq_active[6:8] = 0
            else:
                d.eq_active[:2] = 0
    u = min((orbit_stop if orbit_stop is not None else step)/2500.,1.)
    angle = 2*np.pi*u*u*(3-2*u)*(1.4 if args.overlap else 1.)
    if args.orbit_trace:
        phase=u*u*(3-2*u)
        angle=np.interp(phase,trace_progress,angles)
    if args.align_feed and index_approach is not None:
        rows=read_rows(d)
        a,b=rows[[0,clasp_row]].mean(axis=1)
        if alignment_angle is None:
            alignment_angle=angle
        if step<2450 and engaged is None:
            ra,rb=a[:2]-center,b[:2]-center
            error=np.arctan2(rb[0]*ra[1]-rb[1]*ra[0],rb@ra)
            alignment_angle+=np.clip(.025*error,-.002,.007)
            alignment_height=np.clip(alignment_height+np.clip(.015*(a[2]-b[2]),-.00012,.00012),-.024,.024)
        angle=alignment_angle
        d.mocap_pos[0,2]=alignment_height
    if args.snap_feed:
        if args.landing_guide and 300<step<release_step-120 and not snap_tracking:
            line=read_rows(d)[:clasp_row+1].mean(axis=1)
            radius_now=np.linalg.norm(line[:,:2]-center,axis=1)
            off=np.flatnonzero(abs(radius_now[4:]-.048)>.007)
            last=int(off[0]+3) if len(off) else clasp_row
            if last>=7:
                predicted_z=line[last,2]+.75*(line[last,2]-line[last-3,2])
                err=d.body("snap_socket").xpos[2]-predicted_z
                snap_height_trim=np.clip(snap_height_trim+np.clip(args.landing_guide*.007*err,-.00008,.00008),-.032,.032)
                if step%30==0:
                    landing_trace.append([step*.001,last,float(predicted_z),float(snap_height_trim)])
        if step>1100 and not snap_tracking:
            line=read_rows(d)[:clasp_row+1].mean(axis=1)[:,:2]-center
            arc=np.unwrap(np.arctan2(line[:,1],line[:,0]))
            snap_tracking=arc[-1]-arc[0]>1.65*np.pi
        if snap_tracking and step<release_step-120 and engaged is None:
            socket=d.body("snap_socket")
            goal=socket.xpos+.006*args.snap_profile*socket.xmat.reshape(3,3)[:,2]
            head=d.geom("snap_head").xpos
            a,b=goal[:2]-center,head[:2]-center
            yaw=np.arctan2(b[0]*a[1]-b[1]*a[0],b@a)
            snap_phase_trim=np.clip(snap_phase_trim+np.clip(.004*yaw,-.001,.001),-.55,.55)
            snap_height_trim=np.clip(snap_height_trim+np.clip(args.snap_feed*.005*(goal[2]-head[2]),-.00008,.00008),-.032,.032)
        angle+=snap_phase_trim
        d.mocap_pos[0,2]=snap_height_trim
    rot = np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    d.mocap_pos[0,:2] = center - rot@center
    if args.orbit_trace:
        d.mocap_pos[0,:2]-=(rot@center)/np.linalg.norm(center)*(np.interp(phase,trace_progress,radius)-radius[0])
        d.mocap_pos[0,2]=np.interp(phase,trace_progress,axial)-axial[0]
    if args.withdraw and step>=release_step:
        progress=min((step-release_step)/500.,1.)
        d.mocap_pos[0,:2] -= .20*(rot@center)/np.linalg.norm(center)*progress**2*(3-2*progress)
    if args.predict_feed and orbit_stop is not None:
        d.mocap_pos[0,2]=0.
        base_pos=d.mocap_pos[0].copy()
        if engaged is None and step<release_step-100:
            if (step-orbit_stop)%40==0:
                rows=read_rows(d)
                direction=rows[0].mean(axis=0)[:2]-center
                direction/=max(np.linalg.norm(direction),1.e-9)
                radial=np.r_[direction,0.]
                tangent=np.array([-direction[1],direction[0],0.])
                directions=[np.zeros(3),radial,-radial,tangent,-tangent,np.array([0.,0.,1.]),np.array([0.,0.,-1.])]
                motions=[(v,np.zeros(3)) for v in directions]
                if args.predict_pad:
                    motions.extend((np.zeros(3),v) for v in directions[1:])
                    motions.extend((v,-radial) for v in (tangent,-tangent))
                scored=[]
                for feed_dir,pad_dir in motions:
                    velocity=.055*feed_dir
                    test=copy.copy(d)
                    cost=0.
                    for tick in range(8):
                        offset=np.clip(feed_offset+velocity*((tick+1)*.005),-.025,.025)
                        test.mocap_pos[0]=base_pos+offset
                        if args.predict_pad:
                            test.mocap_pos[mount_id]=d.mocap_pos[mount_id]+np.clip(finger_offset+.09*pad_dir*((tick+1)*.005),-.025,.025)
                        mujoco.mj_step(m,test,nstep=5)
                        edges=read_rows(test)
                        gap=np.linalg.norm(edges[clasp_row]-edges[0],axis=1).max()
                        if args.predict_pad:
                            tab=edges[clasp_row]
                            segment=tab[1]-tab[0]
                            local_load=0.
                            for ci,c in enumerate(test.contact):
                                if cloth_ids.isdisjoint(c.flex) or not any(g>=0 and m.geom_bodyid[g]==distal for g in c.geom): continue
                                point=tab[0]+segment*np.clip((c.pos-tab[0])@segment/max(segment@segment,1.e-12),0,1)
                                if np.linalg.norm(point-c.pos)<.006:
                                    reaction=np.zeros(6)
                                    mujoco.mj_contactForce(m,test,ci,reaction)
                                    local_load+=reaction[0]
                            dist=np.linalg.norm(test.site('g1_b/wuji_right/r_index_finger_tip').xpos-tab.mean(axis=0))
                            gap+=.10*dist+.002*max(0.,1.-local_load/.02)
                        cost+=(tick+1)*gap
                    scored.append(cost)
                choice=int(np.argmin(scored))
                feed_velocity=.055*motions[choice][0]
                finger_velocity=.09*motions[choice][1]
                feed_trace.append([step*.001,choice,float(min(scored)/36)])
            feed_offset=np.clip(feed_offset+.001*feed_velocity,-.025,.025)
            finger_offset=np.clip(finger_offset+.001*finger_velocity,-.025,.025)
        d.mocap_pos[0]=base_pos+feed_offset
        if args.predict_pad:
            if engaged is not None or step>=release_step-100:
                finger_offset*=.96
            d.mocap_pos[mount_id]+=finger_offset
    mujoco.mj_step(m,d)
    if args.snap:
        socket=d.body("snap_socket")
        rel=socket.xmat.reshape(3,3).T@(d.geom("snap_head").xpos-socket.xpos)
        lateral=np.linalg.norm(rel[:2])
        snap_button_force=0.
        for ci,c in enumerate(d.contact):
            if m.geom("snap_button").id not in c.geom or min(c.geom)<0: continue
            if any(m.body(m.geom_bodyid[g]).name.startswith("g1_b/wuji_right/") for g in c.geom):
                reaction=np.zeros(6)
                mujoco.mj_contactForce(m,d,ci,reaction)
                snap_button_force+=reaction[0]
        snap_peak_force=max(snap_peak_force,snap_button_force)
        if step>=1500:
            rows=read_rows(d)
            loop=rows[:clasp_row+1].mean(axis=1)[:,:2]-center
            arc=np.unwrap(np.arctan2(loop[:,1],loop[:,0]))
            if arc[-1]-arc[0]>1.9*np.pi:
                error=np.linalg.norm(rel-[0,0,.002*args.snap_profile])
                if snap_closest is None or error<snap_closest['error_m']:
                    snap_closest=dict(time_s=d.time,error_m=error,relative_head_mm=(1000*rel).tolist(),button_n=snap_button_force)
                if lateral<.005 and rel[2]>.004*args.snap_profile: snap_armed=True
                seated=lateral<.001 and -.001*args.snap_profile<rel[2]<.003*args.snap_profile
                if snap_armed and seated and snap_button_force>.01 and engaged is None:
                    engaged=float(d.time)
                if step>=release_step+500 and engaged is not None and seated and snap_button_force==0.:
                    snap_hold_steps+=1
    if args.wuji_index:
        normal=0.
        for ci,c in enumerate(d.contact):
            if not cloth_ids.isdisjoint(c.flex) and any(g>=0 and m.body(m.geom_bodyid[g]).name.startswith('g1_b/wuji_right/') for g in c.geom):
                if args.track_tab or args.repress:
                    tab=read_rows(d)[clasp_row]
                    segment=tab[1]-tab[0]
                    closest=tab[0]+segment*np.clip((c.pos-tab[0])@segment/max(segment@segment,1.e-12),0,1)
                    if np.linalg.norm(c.pos-closest)>.006:
                        continue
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
            rows=read_rows(d)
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
            if pad_id in c.geom and not cloth_ids.isdisjoint(c.flex):
                wrench=np.zeros(6)
                mujoco.mj_contactForce(m,d,ci,wrench)
                pad_force+=max(0.,wrench[0])
        peak_press_n=max(peak_press_n,pad_force)
        press_contact_samples+=int(pad_force>.01)
    if args.withdraw and step>=release_step+500:
        loop=read_rows(d)[:clasp_row+1].mean(axis=1)
        delta=loop[:,:2]-center
        hold_gap=max(hold_gap,float(np.max(np.abs(np.linalg.norm(delta,axis=1)-.048))))
        theta=np.unwrap(np.arctan2(delta[:,1],delta[:,0]))
        hold_winding_error=max(hold_winding_error,abs((theta[-1]-theta[0])/(2*np.pi)-1))
    if (step+1)%250 == 0:
        line = read_rows(d).mean(axis=1)
        delta = line[:,:2]-center
        radii = np.linalg.norm(delta,axis=1)
        off = np.flatnonzero((radii > .053)|(radii < .045)|(abs(line[:,2])>.04))
        count = int(off[0]) if len(off) else len(line)
        theta = np.unwrap(np.arctan2(delta[:count,1],delta[:count,0]))
        turns = float((theta[-1]-theta[0])/(2*np.pi)) if count>1 else 0.
        cloth = read_rows(d)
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
            gravity_m_s2=m.opt.gravity.tolist(), tail_release_s=release_step*.001 if args.release_tail else None,
            samples=samples,warnings=d.warning.number.tolist())
suffix = ('_gravity' if args.gravity else '') + ('_release' if args.release_tail else '') + ('_overlap' if args.overlap else '')
suffix += '_clasp' if args.clasp else ''
if args.snap:
    suffix+='_snap'
    if args.backing_window: suffix+='_window'
    if args.snap_profile!=1: suffix+=f'_thin{args.snap_profile:g}'
    if args.band_prestrain: suffix+=f'_strain{args.band_prestrain:g}'
    if args.landing_guide:
        suffix+=f'_landing{args.landing_guide}'
        report["landing_guide_trace"]=landing_trace
    if args.snap_feed:
        suffix+=f'_feed{args.snap_feed}'
        report.update(snap_feed_final_height_mm=1000*snap_height_trim,snap_feed_final_angle_rad=snap_phase_trim)
    report.update(physical_snap_pressed_s=engaged,closest_snap_after_wrap=snap_closest,
                  snap_peak_button_force_n=snap_peak_force,snap_seated_unpressed_samples_during_hold=snap_hold_steps,
                  ideal_clasp_engaged_s=None,ideal_seam_constraints_active=d.eq_active[4:6].tolist())
suffix += f'_row{clasp_row}_fit' if args.clasp else ''
suffix += '_firm' if args.firm_strip else ''
suffix += '_precut' if args.precut else ''
suffix += '_pinch' if args.pinch_assist else ''
if args.wuji_index:
    suffix += '_wujiindex'
    if args.two_digit:
        suffix += '_twodigit'
    if args.loaded_index_clasp:
        suffix += f'_loaded{args.index_shift_ms}ms'
        if args.press_after_feed:
            suffix += '_feedback'
        if args.track_tab:
            suffix += '_tracktab'
        if args.radial_press:
            suffix += '_radial'
        if args.align_feed:
            suffix += '_alignfeed'
        if args.repress:
            suffix += '_repress'
            if args.surface_press:
                suffix += '_surface'
            if args.intercept_mm:
                suffix += f'_intercept{args.intercept_mm:g}'
            if args.stage_edge:
                suffix += '_edgestage'
            if args.predict_feed:
                suffix += '_predict'
                if args.predict_pad:
                    suffix += '_pad'
                report['feed_forecast']=feed_trace
            report['second_press_trigger_s']=None if second_press is None else second_press*.001
        report['closest_overlap']=closest_info
    if args.hold_at_overlap:
        suffix += '_hold'
        if args.brake_window_mm!=14.:
            suffix += f'{args.brake_window_mm:g}mm'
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
if args.orbit_trace:
    report['transferred_spool_path']=dict(source=args.orbit_trace.name,turns=float(angles[-1]/(2*np.pi)),
                                          initial_radius_offset_mm=float(1000*(np.linalg.norm(center)-radius[0])))
    import hashlib
    suffix+='_trace'+hashlib.sha256(args.orbit_trace.read_bytes()).hexdigest()[:10]
(OUT/f'spool_orbit_world_frame{suffix}_bench.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report))
