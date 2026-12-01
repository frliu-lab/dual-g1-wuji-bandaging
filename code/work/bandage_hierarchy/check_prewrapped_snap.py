"""Test only closure and release on an initially wrapped strip with two free fastener halves."""
import json
import argparse
from copy import deepcopy
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from build_spool_payout import OUT, build
from check_snap_coupon import attach_snap_to_strip, build_coupon, cut_backing_windows, set_band_rest_strain, vector
from scipy.spatial.transform import Rotation


def run(press, reinforced=False, eyelet=False, contact_release=False, proof_s=1.4, axial_mm=0., open_jaws=False, profile=1., prestrain=0., integrated_mount=False):
    root=build_coupon(False,0.,800.,False,return_xml=True)
    world=root.find("worldbody")
    for elem in list(world):
        if elem.get("name")!="finger_mount":
            world.remove(elem)
    eq=ET.SubElement(root,"equality")
    ET.SubElement(world,"geom",name="mandrel",type="cylinder",size=".048 .14",pos="0 0 .12",
                  quat=".70710678 .70710678 0 0",friction=".8 .005 .0001")
    row=85
    angle=np.arange(row+5)*2*np.pi/row
    ramp=np.clip((angle-(2*np.pi-.7))/.7,0,1)
    radius=.049+.017*profile*ramp*ramp*(3-2*ramp)
    line=np.c_[radius*np.sin(angle),np.zeros(len(angle)),.12+radius*np.cos(angle)]
    line[:,1]+=.001*axial_mm*ramp
    rows=line[:,None,:]+np.array([[0,-.009,0],[0,.009,0]])
    points=rows[::-1].reshape(-1,3)
    strip=build().find(".//flexcomp")
    strip.set("point",vector(points.flat))
    strip.set("element",vector(v for i in range(len(line)-1) for v in (2*i,2*i+1,2*i+2,2*i+1,2*i+3,2*i+2)))
    strip.set("mass",".009")
    world.append(strip)
    for i in (0,row):
        for r in ((i,i+2) if reinforced else (i,)):
            for side in (0,1):
                vertex=2*(len(line)-1-r)+side
                ET.SubElement(eq,"connect",name=f"start_{r}_{side}",body1=f"joint_bandage_strip_{vertex}",anchor="0 0 0",solref=".003 1")
    per_half=4 if reinforced else 2
    attach_snap_to_strip(root,points,row,np.array([0,0,1.]),reinforced,profile)
    if open_jaws:
        for i in range(4):
            jaw=world.find(f".//body[@name='snap_jaw_{i}']")
            pos=np.fromstring(jaw.get("pos"),sep=" ")
            pos[:2]*=.0065/.004
            jaw.set("pos",vector(pos))
    # Substitute a sewn rigid end tab for the triangles under each piece of hardware.
    # The two flexible spans remain connected only through their respective backing.
    spans=((3,row-3),(row+3,len(rows)-1))
    reconstructed={}
    if integrated_mount:
        vertex_names=cut_backing_windows(root,strip,row)
    elif eyelet:
        world.remove(strip)
        for constraint in list(eq): eq.remove(constraint)
        for i,name in ((0,"snap_socket"),(row,"snap_stud")):
            body=world.find(f"body[@name='{name}']")
            pos=np.fromstring(body.get("pos"),sep=" ")
            rot=Rotation.from_quat(np.roll(np.fromstring(body.get("quat"),sep=" "),-1)).as_matrix()
            # Initial holders act only on their own backing and are removed before the proof window.
            for r in (i,i+2):
                for side in (0,1):
                    local=rot.T@(rows[r,side]-pos)
                    ET.SubElement(eq,"connect",body1=name,anchor=vector(local),solref=".003 1")
            skipped=range(3) if i==0 else range(row-2,row+3)
            for r in skipped:
                reconstructed[r]=(name,rot.T@(line[r]-pos))
        per_half=4
        for k,(lo,hi) in enumerate(spans):
            part=deepcopy(strip)
            part.set("name",f"span_{k}")
            part.set("point",vector(rows[lo:hi+1].reshape(-1,3).flat))
            part.set("element",vector(v for i in range(hi-lo) for v in (2*i,2*i+1,2*i+2,2*i+1,2*i+3,2*i+2)))
            part.set("mass",str(.009*(hi-lo)/(len(line)-1)))
            world.append(part)
            seams=[(lo,"snap_socket"),(hi,"snap_stud")] if k==0 else [(lo,"snap_stud")]
            for r,name in seams:
                for side in (0,1):
                    ET.SubElement(eq,"connect",body1=f"span_{k}_{2*(r-lo)+side}",body2=name,anchor="0 0 0",solref=".003 1")
    model=mujoco.MjModel.from_xml_string(ET.tostring(root,encoding="unicode"))
    set_band_rest_strain(model,prestrain)
    data=mujoco.MjData(model)
    mujoco.mj_forward(model,data)
    if integrated_mount:
        vertex_ids=np.array([[model.body(n).id for n in pair] for pair in vertex_names])
        if not np.allclose(data.xpos[vertex_ids],rows,atol=1.e-7,rtol=0):
            raise ValueError("Compiled material vertices differ from the registered strip")
    distal=model.body("g1_b/wuji_right/r_index_finger_distal").id
    g=next(g for g in range(model.ngeom) if model.geom_bodyid[g]==distal)
    mesh=model.geom_dataid[g]
    verts=model.mesh_vert[model.mesh_vertadr[mesh]:model.mesh_vertadr[mesh]+model.mesh_vertnum[mesh]]
    pad=verts@data.geom_xmat[g].reshape(3,3).T+data.geom_xpos[g]
    pad_local=data.xmat[distal].reshape(3,3).T@(pad[np.argmin(pad[:,2])]-data.xpos[distal])
    mount=data.mocap_pos[0].copy()
    cap=data.geom("snap_button").xpos.copy()
    mount+=cap+[0,0,.007]-pad[np.argmin(pad[:,2])]
    button=model.geom("snap_button").id
    zone=model.flex_vertadr[0]+np.arange(model.flex_vertnum[0])
    samples=[]
    captured=False
    seated_count=0
    max_gap=0.
    max_winding_error=0.
    max_exposed_gap=0.
    min_fraction_fit=1.
    max_button_force=0.
    peak_mandrel_n=0.
    withdraw_contacts=0
    dt=model.opt.timestep
    retreat=mount.copy()+[0,0,.06]
    initial_contacts=[]
    upper_released=None
    socket_released=None
    force=0.
    proof_start=1.95 if contact_release else 1.60
    for step in range(round((proof_start+proof_s)/dt)):
        t=step*dt
        if upper_released is None and (t>=.4 or (contact_release and force>.025)):
            data.eq_active[per_half:2*per_half]=0
            upper_released=t
        if socket_released is None and t>=(1.75 if contact_release else 1.40):
            data.eq_active[:per_half]=0
            socket_released=t
        socket=data.body("snap_socket")
        head=data.geom("snap_head").xpos
        cap=data.geom("snap_button").xpos
        relative=socket.xmat.reshape(3,3).T@(head-socket.xpos)
        normal=socket.xmat.reshape(3,3)[:,2]
        point=data.xpos[distal]+data.xmat[distal].reshape(3,3)@pad_local
        if press and t<(1.65 if contact_release else 1.15) and not (contact_release and captured):
            lateral=socket.xmat.reshape(3,3)@np.r_[relative[:2],0.]
            clearance=.006*(1-np.clip(t/.38,0.,1.)) if t<.4 else -.0018
            target=cap+clearance*normal-np.clip(.4*lateral,-.003,.003)
            if contact_release and force>1.8:
                target+=min(.003,(force-1.8)*.001)*normal
            error=target-point
            mount+=error*min(.12,.055*dt/max(np.linalg.norm(error),1.e-9))
        else:
            error=retreat-mount
            mount+=error*min(1.,.20*dt/max(np.linalg.norm(error),1.e-9))
        data.mocap_pos[0]=mount
        mujoco.mj_step(model,data)
        if step==0:
            for c in sorted(data.contact,key=lambda item:item.dist)[:10]:
                initial_contacts.append(dict(distance_mm=1000*c.dist,parts=[
                    model.body(model.geom_bodyid[g]).name if g>=0 else f"strip element {elem}"
                    for g,elem in zip(c.geom,c.elem)]))
        force=0.
        mandrel_n=0.
        contact=False
        for ci,c in enumerate(data.contact):
            if model.geom("mandrel").id in c.geom:
                wrench=np.zeros(6)
                mujoco.mj_contactForce(model,data,ci,wrench)
                mandrel_n+=max(0.,wrench[0])
            bodies=[model.body(model.geom_bodyid[g]).name for g in c.geom if g>=0]
            if any("wuji_right" in b for b in bodies) and (max(c.flex)>=0 or any(b.startswith("snap_") for b in bodies)):
                contact=True
                if button in c.geom:
                    reaction=np.zeros(6)
                    mujoco.mj_contactForce(model,data,ci,reaction)
                    force+=reaction[0]
        max_button_force=max(max_button_force,force)
        seated=np.linalg.norm(relative[:2])<.001 and -.001*profile<relative[2]<.003*profile
        captured|=bool(seated and force>.01)
        if integrated_mount:
            sheet=data.xpos[vertex_ids[:row+1]].mean(axis=1)
        elif eyelet:
            sheet=np.empty_like(line)
            for k,(lo,hi) in enumerate(spans):
                start=model.flex_vertadr[k]
                sheet[lo:hi+1]=data.flexvert_xpos[start:start+model.flex_vertnum[k]].reshape(-1,2,3).mean(axis=1)
            for r,(name,local) in reconstructed.items():
                body=data.body(name)
                sheet[r]=body.xpos+body.xmat.reshape(3,3)@local
            sheet=sheet[:row+1]
        else:
            sheet=data.flexvert_xpos[zone].reshape(-1,2,3)[::-1][:row+1].mean(axis=1)
        polar=np.unwrap(np.arctan2(sheet[:,0],sheet[:,2]-.12))
        turns=(polar[-1]-polar[0])/(2*np.pi)
        radial=np.abs(np.hypot(sheet[:,0],sheet[:,2]-.12)-.048)
        gap=np.max(radial)
        if t>=proof_start:
            peak_mandrel_n=max(peak_mandrel_n,mandrel_n)
            seated_count+=int(seated and not contact)
            withdraw_contacts+=int(contact)
            max_gap=max(max_gap,gap)
            max_exposed_gap=max(max_exposed_gap,float(max(radial[3:row-2])))
            min_fraction_fit=min(min_fraction_fit,float(np.mean(radial<=.005)))
            max_winding_error=max(max_winding_error,abs(turns-1.))
        if step%40==0:
            samples.append(dict(time_s=t,head_in_socket_mm=(1000*relative).tolist(),button_n=force,turns=turns,radial_error_mm=1000*gap))
    return dict(press=press,reinforced_stitches=reinforced,cutout_backing=eyelet,contact_triggered_release=contact_release,
                initial_axial_offset_mm=axial_mm,open_jaws=open_jaws,profile=profile,
                integrated_mount=integrated_mount,
                longitudinal_rest_shortening=prestrain,peak_proof_mandrel_normal_sum_n=peak_mandrel_n,
                upper_fixture_released_s=upper_released,socket_fixture_released_s=socket_released,
                captured_under_pressure=captured,peak_button_force_n=max_button_force,
                initial_deepest_contacts=initial_contacts,
                retained_unassisted_s=dt*seated_count,window_s=proof_s,withdraw_contact_samples=withdraw_contacts,
                max_exposed_strip_radial_error_mm=1000*max_exposed_gap,min_fraction_within_5mm=min_fraction_fit,
                free_hold_radial_error_mm=1000*max_gap,free_hold_winding_error_turns=max_winding_error,
                fixture_active_at_end=data.eq_active[:2*per_half].tolist(),warnings=data.warning.number.tolist(),samples=samples)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--profile",type=float)
    parser.add_argument("--prestrain",type=float,default=0.)
    parser.add_argument("--offset-mm",type=float,default=0.)
    parser.add_argument("--open-jaws",action="store_true")
    parser.add_argument("--no-press",action="store_true")
    parser.add_argument("--integrated-mount",action="store_true")
    args=parser.parse_args()
    if args.profile is not None:
        if not .25<=args.profile<=1: parser.error("Profile must be between .25 and 1")
        result=run(not args.no_press,True,True,True,5.,args.offset_mm,args.open_jaws,args.profile,args.prestrain,args.integrated_mount)
        name=f"prewrapped_snap_profile_{args.profile:g}"
        if args.prestrain: name+=f"_strain{args.prestrain:g}"
        if args.offset_mm: name+=f"_offset{args.offset_mm:g}"
        if args.open_jaws: name+="_open"
        if args.no_press: name+="_nopress"
        if args.integrated_mount: name+="_shared"
        (OUT/(name+".json")).write_text(json.dumps(result,indent=2)+"\n")
        print({k:result[k] for k in ("captured_under_pressure","peak_button_force_n","retained_unassisted_s","free_hold_radial_error_mm")})
        raise SystemExit(0)
    report=dict(scope="Initially wrapped strip on fixed horizontal mandrel; guided finger mount, no robot winding",
                trials=[run(True),run(False),run(True,True),run(False,True),run(True,True,True),run(False,True,True),
                        run(True,True,True,True),run(False,True,True,True)]+[
                        run(True,True,True,True,5.,axial_mm=off) for off in (-1.,0.,1.)]+[
                        run(True,True,True,True,5.,open_jaws=True)])
    (OUT/"prewrapped_cloth_snap.json").write_text(json.dumps(report,indent=2)+"\n")
    print([(t["captured_under_pressure"],t["retained_unassisted_s"],t["peak_button_force_n"]) for t in report["trials"]])
