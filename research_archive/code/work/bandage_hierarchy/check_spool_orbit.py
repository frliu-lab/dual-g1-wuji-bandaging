"""Measure material winding on a stationary cylinder under prescribed handle motion."""
import json
import argparse
import xml.etree.ElementTree as ET
import mujoco
import numpy as np
from build_spool_payout import build, OUT

parser = argparse.ArgumentParser()
parser.add_argument('--gravity', action='store_true', help='Horizontal mandrel, gravity along the negative x axis')
parser.add_argument('--release-tail', action='store_true', help='Remove the two start fixtures after the winding motion')
parser.add_argument('--overlap', action='store_true', help='Three drum turns and 1.4 orbital turns for overlap')
parser.add_argument('--clasp', action='store_true', help='Test an ideal clasp on material row 87 under load')
parser.add_argument('--clasp-row', type=int, default=87)
parser.add_argument('--firm-strip', action='store_true', help='Sensitivity test with a lower compliance edge model')
args = parser.parse_args()
if args.clasp and not (args.overlap and args.release_tail):
    parser.error('--clasp requires --overlap and --release-tail')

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
if args.clasp:
    m.eq_data[4:6,:6] = 0.  # Capture the vertex centres when the overlap reaches them.
d = mujoco.MjData(m)
samples = []
engaged = None
for step in range(3500 if args.release_tail else 3000):
    if args.clasp and engaged is None and 1500 <= step < 2500:
        rows = d.flexvert_xpos.reshape(-1,2,3)[::-1]
        delta = rows[:clasp_row+1].mean(axis=1)[:,:2]-center
        arc = np.unwrap(np.arctan2(delta[:,1],delta[:,0]))
        if arc[-1]-arc[0] > 1.9*np.pi and np.linalg.norm(rows[0]-rows[clasp_row],axis=1).max() <= .003:
            d.eq_active[4:6] = 1
            engaged = float(d.time)
    if args.release_tail and step == 2500:
        d.eq_active[2:4] = 0
        if args.clasp:
            d.eq_active[:2] = 0
    u = min(step/2500.,1.)
    angle = 2*np.pi*u*u*(3-2*u)*(1.4 if args.overlap else 1.)
    rot = np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    d.mocap_pos[0,:2] = center - rot@center
    mujoco.mj_step(m,d)
    if (step+1)%250 == 0:
        line = d.flexvert_xpos.reshape(-1,2,3).mean(axis=1)[::-1]
        delta = line[:,:2]-center
        radii = np.linalg.norm(delta,axis=1)
        off = np.flatnonzero((radii > .053)|(radii < .045)|(abs(line[:,2])>.04))
        count = int(off[0]) if len(off) else len(line)
        theta = np.unwrap(np.arctan2(delta[:count,1],delta[:count,0]))
        turns = float((theta[-1]-theta[0])/(2*np.pi)) if count>1 else 0.
        cloth = d.flexvert_xpos.reshape(-1,2,3)[::-1]
        seam_distances = np.linalg.norm(cloth[48:]-cloth[0],axis=2).max(axis=1)
        loop_angle = np.unwrap(np.arctan2(delta[:clasp_row+1,1],delta[:clasp_row+1,0]))
        samples.append(dict(time_s=float(d.time), contiguous_turns=turns, contiguous_rows=count,
                            loop_winding_turns=float((loop_angle[-1]-loop_angle[0])/(2*np.pi)),
                            loop_max_radial_gap_mm=float((radii[:clasp_row+1].max()-.048)*1000),
                            loop_max_axial_mm=float(abs(line[:clasp_row+1,2]).max()*1000),
                            nearest_remote_row=int(np.argmin(seam_distances))+48,
                            overlap_gap_mm=float(seam_distances.min()*1000),
                            tail_error_mm=float(1000*np.linalg.norm(line[0]-tail))))
report=dict(scope='World-frame cloth, prescribed circular handle motion, mandrel bench',
            loop_rest_length_m=float(loop_rest), nominal_contact_circumference_m=float(2*np.pi*.049),
            ideal_clasp_engaged_s=engaged, final_constraints_active=d.eq_active.tolist(),
            gravity_m_s2=m.opt.gravity.tolist(), tail_release_s=2.5 if args.release_tail else None,
            samples=samples,warnings=d.warning.number.tolist())
suffix = ('_gravity' if args.gravity else '') + ('_release' if args.release_tail else '') + ('_overlap' if args.overlap else '')
suffix += '_clasp' if args.clasp else ''
suffix += f'_row{clasp_row}_fit' if args.clasp else ''
suffix += '_firm' if args.firm_strip else ''
(OUT/f'spool_orbit_world_frame{suffix}_bench.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report))
