"""Guided axial coupon test of a proposed four-jaw snap, pressed by a Wuji index."""
from copy import deepcopy
import json
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from build_spool_payout import SOURCE, OUT
from scipy.spatial.transform import Rotation


def vector(values):
    return " ".join(map(str, values))


def set_band_rest_strain(model, fraction):
    """Shorten the longitudinal component of each band edge, preserving the 18 mm width."""
    if not 0.<=fraction<=.02: raise ValueError("Rest-length screen covers zero to two percent")
    if not fraction: return
    for f in range(model.nflex):
        name=mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_FLEX,f)
        if name not in ("joint_bandage_strip","roll_remnant") and not name.startswith(("span_","snap_span_")):
            continue
        start=model.flex_edgeadr[f]
        for e in range(start,start+model.flex_edgenum[f]):
            a,b=model.flex_edge[e]
            if a//2==b//2: continue
            width=.018 if a%2!=b%2 else 0.
            old=model.flexedge_length0[e]
            model.flexedge_length0[e]=np.sqrt(width**2+(1-fraction)**2*max(0.,old**2-width**2))


def attach_snap_to_strip(root, points, row, outward, reinforced=False, profile=1.):
    """Mount each half to a material triangle. No constraint joins the two halves."""
    rows=points.reshape(-1,2,3)[::-1]
    def frame(i):
        width=rows[i,1]-rows[i,0]
        width/=np.linalg.norm(width)
        tangent=rows[i+1].mean(axis=0)-rows[i].mean(axis=0)
        normal=np.cross(width,tangent)
        normal/=np.linalg.norm(normal)
        return width,normal
    sign=1 if frame(0)[1]@outward>0 else -1
    for i,name in ((0,"socket"),(row,"stud")):
        width,normal=frame(i)
        normal=sign*normal
        rot=np.column_stack((width,np.cross(normal,width),normal))
        local_z=(.0025 if name=="socket" else -.0065)*profile
        pos=rows[i].mean(axis=0)+local_z*normal
        body=ET.SubElement(root.find("worldbody"),"body",name="snap_"+name,pos=vector(pos),
                           quat=vector(np.roll(Rotation.from_matrix(rot).as_quat(),1)))
        ET.SubElement(body,"freejoint",name="snap_"+name+"_free")
        common=dict(solref=".002 1",solimp=".96 .995 .0003",friction=".4 .005 .0001")
        if name=="socket":
            ET.SubElement(body,"geom",name="snap_back",type="cylinder",pos=vector([0,0,-.0025*profile]),size=vector([.006,.0007*profile]),mass=".002",**common)
            for k,axis in enumerate(([1,0,0],[-1,0,0],[0,1,0],[0,-1,0])):
                loc=np.r_[.004*np.array(axis)[:2],.004*profile]
                jaw=ET.SubElement(body,"body",name=f"snap_jaw_{k}",pos=vector(loc))
                ET.SubElement(jaw,"joint",name=f"snap_spring_{k}",type="slide",axis=vector(axis),
                              stiffness="800",damping=".15",limited="true",range="0 .004")
                shape="sphere" if profile==1 else "ellipsoid"
                size=".002" if profile==1 else vector([.002,.002,.002*profile])
                ET.SubElement(jaw,"geom",name=f"snap_detent_{k}",type=shape,size=size,mass=".0003",**common)
        else:
            for g,shape,size,z,mass in (("head","sphere",".0028",0,".001"),("stem","cylinder",".0013 .0025",.0035,".0004"),
                                        ("button","cylinder",".006 .0008",.0065,".002")):
                if profile!=1:
                    if shape=="sphere":
                        shape,size="ellipsoid",vector([.0028,.0028,.0028*profile])
                    else:
                        radius,half=map(float,size.split())
                        size=vector([radius,half*profile])
                ET.SubElement(body,"geom",name="snap_"+g,type=shape,size=size,pos=vector([0,0,z*profile]),mass=mass,**common)
        stitches=[(i,0),(i,1),(i+1,0)]
        if reinforced:
            ends=(i,i+2) if i==0 else (i-1,i+1)
            stitches=[(r,side) for r in ends for side in (0,1)]
        for j,(r,side) in enumerate(stitches):
            vertex=2*(len(rows)-1-r)+side
            ET.SubElement(root.find("equality"),"connect",name=f"snap_{name}_fabric_{j}",body1=f"joint_bandage_strip_{vertex}",
                          body2="snap_"+name,anchor="0 0 0",solref=".003 1")


def cut_backing_windows(root,strip,row):
    """Bridge two cutouts with the sewn backing, preserving all old material anchors."""
    rows=np.fromstring(strip.get("point"),sep=" ").reshape(-1,2,3)[::-1]
    world,eq=root.find("worldbody"),root.find("equality")
    world.remove(strip)
    replacements={}
    for name,indices in (("snap_socket",range(3)),("snap_stud",range(row-2,row+3))):
        body=world.find(f"body[@name='{name}']")
        pos=np.fromstring(body.get("pos"),sep=" ")
        rot=Rotation.from_quat(np.roll(np.fromstring(body.get("quat"),sep=" "),-1)).as_matrix()
        for r in indices:
            for side in (0,1):
                old=f"joint_bandage_strip_{2*(len(rows)-1-r)+side}"
                new=f"{name}_edge_{r}_{side}"
                ET.SubElement(body,"body",name=new,pos=vector(rot.T@(rows[r,side]-pos)))
                replacements[old]=new
    spans=((3,row-3),(row+3,len(rows)-1))
    for k,(lo,hi) in enumerate(spans):
        part=deepcopy(strip)
        part.set("name",f"snap_span_{k}")
        part.set("point",vector(rows[lo:hi+1].reshape(-1,3).flat))
        part.set("element",vector(v for i in range(hi-lo) for v in (2*i,2*i+1,2*i+2,2*i+1,2*i+3,2*i+2)))
        part.set("mass",str(float(strip.get("mass"))*(hi-lo)/(len(rows)-1)))
        world.append(part)
        for r in range(lo,hi+1):
            for side in (0,1):
                replacements[f"joint_bandage_strip_{2*(len(rows)-1-r)+side}"]=f"snap_span_{k}_{2*(r-lo)+side}"
    for link in list(eq):
        if link.get("name","").startswith(("snap_socket_fabric_","snap_stud_fabric_")):
            eq.remove(link)
            continue
        for key in ("body1","body2"):
            if link.get(key) in replacements: link.set(key,replacements[link.get(key)])
    for k,(lo,hi) in enumerate(spans):
        seams=[(lo,"snap_socket"),(hi,"snap_stud")] if k==0 else [(lo,"snap_stud")]
        for r,name in seams:
            for side in (0,1):
                ET.SubElement(eq,"connect",body1=f"snap_span_{k}_{2*(r-lo)+side}",body2=name,anchor="0 0 0",solref=".003 1")
    return [[replacements[f"joint_bandage_strip_{2*(len(rows)-1-r)+side}"] for side in (0,1)] for r in range(len(rows))]


def build_coupon(open_jaws, offset_mm, stiffness, compliant, return_xml=False):
    root = ET.Element("mujoco")
    ET.SubElement(root, "compiler", angle="radian")
    ET.SubElement(root, "option", timestep=".0005", integrator="implicitfast")
    ET.SubElement(ET.SubElement(root,"default"),"geom",solref=".002 1",solimp=".96 .995 .0003")
    world = ET.SubElement(root, "worldbody")
    asset = ET.SubElement(root, "asset")
    actuator = ET.SubElement(root, "actuator")
    src = ET.parse(SOURCE)
    finger = deepcopy(src.find(".//body[@name='g1_b/wuji_right/r_index_finger_proximal']"))
    finger.set("pos", "0 0 0")
    finger.set("quat", "1 0 0 0")
    mount = ET.SubElement(world, "body", name="finger_mount", mocap="true", pos="0 0 .20")
    mount.append(finger)
    meshes = set()
    for body in finger.iter("body"):
        for geom in body.findall("geom"):
            if geom.get("contype") == "0":
                body.remove(geom)
            else:
                geom.attrib.pop("material", None)
                meshes.add(geom.attrib["mesh"])
    for mesh in src.findall("./asset/mesh"):
        if mesh.get("name") in meshes:
            asset.append(deepcopy(mesh))
    for drive in src.find("actuator"):
        if drive.get("joint", "").startswith("g1_b/wuji_right/r_index_finger_"):
            actuator.append(deepcopy(drive))
    stud = ET.SubElement(world, "body", name="stud", pos=vector([offset_mm*.001,0,.008]))
    if compliant:
        for i,axis in enumerate(("1 0 0","0 1 0")):
            ET.SubElement(stud,"joint",name=f"lateral_{i}",type="slide",axis=axis,stiffness="15",damping=".06")
    ET.SubElement(stud, "joint", name="travel", type="slide", axis="0 0 1",
                  stiffness="7", damping=".08", limited="true", range="-.015 .020")
    if compliant:
        for i,axis in enumerate(("1 0 0","0 1 0","0 0 1")):
            ET.SubElement(stud,"joint",name=f"tilt_{i}",type="hinge",axis=axis,stiffness=".001",damping=".0001")
    ET.SubElement(stud, "geom", name="head", type="sphere", size=".0028", mass=".001")
    ET.SubElement(stud, "geom", name="stem", type="cylinder", size=".0013 .0025", pos="0 0 .0035", mass=".0004")
    ET.SubElement(stud, "geom", name="button", type="cylinder", size=".006 .0008", pos="0 0 .0065", mass=".002")
    for i, axis in enumerate(([1,0,0],[-1,0,0],[0,1,0],[0,-1,0])):
        pos = (.0065 if open_jaws else .0040)*np.array(axis, dtype=float)
        pos[2] = .004
        body = ET.SubElement(world, "body", name=f"jaw_{i}", pos=vector(pos))
        ET.SubElement(body, "joint", name=f"spring_{i}", type="slide", axis=vector(axis),
                      stiffness=str(stiffness), damping=".15", limited="true", range="0 .004")
        ET.SubElement(body, "geom", name=f"detent_{i}", type="sphere", size=".002", mass=".0003",
                      solref=".0015 1", friction=".4 .005 .0001")
    ET.SubElement(world, "geom", name="socket_floor", type="box", pos="0 0 -.0035", size=".009 .009 .001")
    return root if return_xml else mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def run(open_jaws=False, press=True, offset_mm=0., stiffness=800., compliant=False, stroke_limit=None,
        shear_n=0., eccentric_mm=0.):
    model = build_coupon(open_jaws, offset_mm, stiffness, compliant)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model,data)
    distal = model.body("g1_b/wuji_right/r_index_finger_distal").id
    geom = next(g for g in range(model.ngeom) if model.geom_bodyid[g] == distal)
    mesh = model.geom_dataid[geom]
    vertices = model.mesh_vert[model.mesh_vertadr[mesh]:model.mesh_vertadr[mesh]+model.mesh_vertnum[mesh]]
    points = data.geom_xpos[geom] + vertices@data.geom_xmat[geom].reshape(3,3).T
    bottom = points[np.argmin(points[:,2])]
    start = data.mocap_pos[0] + np.array([0,0,.019])-bottom
    button = model.geom("button").id
    stud = model.body("stud").id
    peak = 0.
    proof_height = []
    proof_radius = []
    proof_contact = 0
    samples = []
    seated_stroke=1. if stroke_limit is None else stroke_limit
    for step in range(6000):
        t = step*model.opt.timestep
        stroke = min(t/.7,1.)*(1-np.clip((t-.9)/.45,0,1)) if press else 0.
        if stroke_limit is None and t<.7 and data.geom("head").xpos[2]<.0022:
            seated_stroke=min(seated_stroke,stroke)
        data.mocap_pos[0] = start+[offset_mm*.001,0,-.012*min(stroke,seated_stroke)+.05*np.clip((t-1.)/.35,0,1)]
        # The later high-load extraction checks that the head can leave the socket.
        load = .16 if 1.45<=t<2.45 else (2.5 if t>=2.45 else 0.)
        data.xfrc_applied[stud,2] = load
        if 1.45<=t<2.45:
            data.xfrc_applied[stud,0]=shear_n
            data.xfrc_applied[stud,4]=-eccentric_mm*.001*load
        else:
            data.xfrc_applied[stud,0]=data.xfrc_applied[stud,4]=0.
        mujoco.mj_step(model, data)
        finger_force = 0.
        touching = False
        for ci,c in enumerate(data.contact):
            bodies = [model.body(model.geom_bodyid[g]).name for g in c.geom]
            if "stud" in bodies and any("wuji_right" in b for b in bodies):
                touching = True
                if button in c.geom:
                    wrench = np.zeros(6)
                    mujoco.mj_contactForce(model,data,ci,wrench)
                    finger_force += wrench[0]
        height = float(data.geom("head").xpos[2])
        if t<.9:
            peak = max(peak,finger_force)
        if 1.45<=t<2.45:
            proof_height.append(height)
            proof_radius.append(float(np.linalg.norm(data.geom("head").xpos[:2])))
            proof_contact += int(touching)
        if step%40==0:
            samples.append(dict(t_s=t,head_z_mm=height*1000,finger_normal_n=finger_force,external_pull_n=load))
    return dict(open_jaws=open_jaws,press=press,offset_mm=offset_mm,jaw_stiffness_n_m=stiffness,peak_button_contact_n=peak,
                compliant_backing=compliant,seated_stroke=seated_stroke,
                proof_shear_n=shear_n,proof_eccentric_mm=eccentric_mm,max_proof_radius_mm=1000*max(proof_radius),
                max_head_z_during_proof_mm=1000*max(proof_height),proof_samples=len(proof_height),
                finger_contact_samples_during_proof=proof_contact,extracted_at_2p5n=height>.007,
                retained=bool(peak>.01 and min(proof_height)>-.001 and max(proof_height)<.004 and max(proof_radius)<.001
                              and proof_contact==0 and not data.warning.number.any()),
                warnings=data.warning.number.tolist(),samples=samples)


if __name__ == "__main__":
    nominal=run()
    report = dict(scope="Axially guided or spring-backed six-DOF snap coupon, assumed stiffness; no cloth or G1 arms",
                  proof_pull_n=.16,proof_duration_s=1.,jaw_stiffness_n_m=800.,
                  trials=[nominal,run(press=False),run(open_jaws=True,stroke_limit=nominal["seated_stroke"])]+[
                      run(offset_mm=off,stiffness=k) for off in (-.25,.25) for k in (600.,1000.)]+[
                      run(offset_mm=off,compliant=True) for off in (-.25,0.,.25)]+[
                      run(compliant=True,offset_mm=.25,shear_n=shear,eccentric_mm=lever)
                      for shear,lever in ((.08,0.),(-.08,0.),(.08,4.),(-.08,-4.))])
    (OUT/"wuji_snap_coupon.json").write_text(json.dumps(report,indent=2)+"\n")
    print([(trial["retained"],trial["peak_button_contact_n"],trial["max_head_z_during_proof_mm"]) for trial in report["trials"]])
