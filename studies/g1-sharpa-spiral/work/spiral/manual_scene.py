from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation

base=Path(__file__).resolve().parent
out=base.parents[1]/'outputs/video_retarget'
g1=base.parent/'holosoma/src/holosoma_retargeting/holosoma_retargeting/models/g1'
sides=('right','left')
center=np.array([.363,.0,.996])
axis=np.array([.0,.978,.209])
axis/=np.linalg.norm(axis)
front=np.array([1.,0,0])
up=np.cross(front,axis)
radius=.046
roll_radius=.029
orbit=.106
def values(v):
    return ' '.join(map(str,v))
def quat(matrix):
    return values(np.roll(Rotation.from_matrix(matrix).as_quat(),1))
def radial(theta):
    return np.cos(theta)*up+np.sin(theta)*front
def build(grips=False,web=False,tools=False,refine=0):
    root=ET.parse(g1/'g1_29dof.xml').getroot()
    for child in list(root):
        if child.tag not in ('asset','worldbody','compiler','contact'): root.remove(child)
    root.find('compiler').attrib.pop('meshdir')
    assets=root.find('asset')
    for mesh in list(assets):
        if 'rubber' in mesh.get('name',''): assets.remove(mesh)
        elif mesh.get('file'):mesh.set('file',str(g1/'assets'/mesh.get('file')))
    world=root.find('worldbody')
    world.find('body').set('pos','0 0 .79')
    for node in list(world.iter('geom')):
        if node.get('contype')!='0':node.set('group','3')
        elif node.get('rgba','').startswith('0.7'):node.set('rgba','.71 .77 .82 1')
        else:node.set('rgba','.055 .079 .125 1')
    contact=root.find('contact')
    if contact is None:contact=ET.SubElement(root,'contact')
    for side,sign in zip(sides,(-1,1)):
        folder=base/(side+'_sharpa_wave')
        hand=ET.parse(folder/(folder.name+'.xml')).getroot()
        wrist=world.find(".//body[@name='"+side+"_wrist_yaw_link']")
        wrist.remove(wrist.find('body'))
        for mesh in hand.findall('asset/mesh'):
            if mesh.get('file'):mesh.set('file',str(folder/'meshes'/mesh.get('file')))
            if not any(m.get('name')==mesh.get('name') for m in assets):assets.append(mesh)
        palm=hand.find('worldbody/body')
        palm.set('pos','.0415 0 0')
        palm.set('quat',quat(np.array([[0,0,1],[-sign,0,0],[0,-sign,0]])))
        for node in palm.iter():
            node.attrib.pop('class',None)
            if node.tag=='geom' and node.get('contype')=='0':
                node.set('rgba','.085 .22 .29 1' if 'elastomer' in node.get('mesh','') else '.35 .50 .61 1')
        wrist.append(palm)
        contact.extend(list(hand.find('contact')))
    for node in list(contact):
        if 'rubber' in str(node.attrib):contact.remove(node)
    ET.SubElement(world,'geom',name='forearm',type='capsule',fromto=values(np.r_[center-.28*axis,center+.255*axis]),size=str(radius),rgba='.76 .53 .36 1')
    reel=ET.SubElement(world,'body',name='roll',mocap='true',pos=values(center+orbit*up),quat=quat(np.column_stack([front,-up,axis])))
    ET.SubElement(reel,'geom',name='roll',type='cylinder',size=f'{roll_radius} .049',rgba='.94 .95 .90 1')
    for k in [-1,1]:
        ET.SubElement(reel,'geom',name='core'+str(k),type='cylinder',size='.012 .0005',pos=f'0 0 {k*.049}',rgba='.12 .29 .38 1',contype='0',conaffinity='0')
    ribbon=ET.SubElement(world,'body',name='span',mocap='true',pos='0 0 0')
    length=np.sqrt(orbit**2-(.047+roll_radius)**2)
    ET.SubElement(ribbon,'geom',name='span',contype='0',conaffinity='0',type='box',size=values([.049,length/2,.0008]),group='3')
    ET.SubElement(root,'visual')
    ET.SubElement(root.find('visual'),'global',offwidth='1600',offheight='1200')
    if grips:
        if grips in ('pads','bare'):
            for side in sides:
                for finger in ('thumb','index','middle'):
                    nm=side+'_'+finger
                    body=world.find(".//geom[@name='"+nm+"_elastomer']/..")
                    offset=[.02209171,.0005724,0] if finger=='thumb' else [.01826108,.00173798,0]
                    ET.SubElement(body,'geom',pos=values(offset),type='sphere',size='.0095',name=nm+'_cap',mass='.0005',group='3')
        reel.find('geom').set('size','.021 .021')
        for sign in (-1,1):
            ET.SubElement(reel,'geom',name='sleeve'+str(sign),type='cylinder',size='.027 .0205',pos=f'0 0 {sign*.042}',rgba='.15 .35 .41 1')
            reel.find(f"geom[@name='core{sign}']").set("pos",f'0 0 {sign*.0626}')
        ribbon.find('geom').set('size',values([.021,.068,.0008]))
        ribbon.find('geom').set('contype','1')
        ribbon.find('geom').set('conaffinity','1')
        world.find("geom[@name='forearm']").set('size','.0474')
        if grips=='bare':
            for sign in (-1,1):
                reel.remove(reel.find(f"geom[@name='sleeve{sign}']"))
                reel.remove(reel.find(f"geom[@name='core{sign}']"))
            reel.find('geom').set('size','.027 .059')
            ribbon.find('geom').set('size',values([.059,.068,.0008]))
            ribbon.find('geom').set('contype','0')
            ribbon.find('geom').set('conaffinity','0')
            world.find("geom[@name='forearm']").set('size','.049')
    if tools:
        ET.SubElement(ET.SubElement(world,'body',name='desk'),'geom',name='worktop',type='box',size='.247 .45 .016',pos='.415 0 .714',group='3')
        for idx in [0,1]:
            body=ET.SubElement(world,'body',name='shear'+str(idx),mocap='true',pos='0 0 -2')
            z=.00055*(2*idx-1)
            ET.SubElement(body,'geom',name='edge'+str(idx),type='box',size='.00155 .085 .00052',pos=values([0,.085,z]),group='3')
            r=[.086,.063][idx]
            ET.SubElement(body,'geom',name='neck'+str(idx),type='capsule',size='.003',fromto=values([0,0,z,r,-.055,(2*idx-1)*.003]),group='3')
            ET.SubElement(body,'geom',name='grip'+str(idx),type='capsule',size='.0055 .018',pos=values([r,-.079,0]),quat='.70710678 .70710678 0 0',group='3')
    if web:
        ET.SubElement(assets,'texture',type='2d',name='weave',height='512',width='512',builtin='flat',rgb1='1 1 1')
        ET.SubElement(assets,'material',name='cotton',texture='weave',specular='.035',shininess='.08',texuniform='false')
        reel.find('geom').set('material','cotton')
        # A display skin. The renderer replaces these rest vertices with the
        # independently integrated textile state for each frame.
        count=120*11
        vertices=np.array([[i*.0115,j*.0118,0.] for i in range(120) for j in range(11)])
        faces=[]
        for r in range(119):
            for j in range(10):
                a=r*11+j
                faces.extend([[a,a+11,a+1],[a+1,a+11,a+12]])
        uv=np.array([[j/10.,i*.0115/.118] for i in range(120) for j in range(11)])
        skin=ET.SubElement(assets,'skin',name='gauze',vertex=values(vertices.flatten()),material='cotton',
                           face=values(np.array(faces).flatten()),texcoord=values(uv.flatten()),rgba='.965 .953 .906 1')
        ET.SubElement(skin,'bone',body='world',bindpos='0 0 0',bindquat='1 0 0 0',
                      vertid=values(range(count)),vertweight=values([1]*count))
        if tools:
            import copy
            tail=copy.deepcopy(skin)
            tail.set('name','supply')
            assets.append(tail)
            # Reverse the winding for the visible underside of each sheet.
            for piece in (skin,tail):
                backface=copy.deepcopy(piece)
                backface.set('name',piece.get('name')+'_back')
                backface.set('face',values(np.array(faces)[:,::-1].flatten()))
                assets.append(backface)
            for flip in (False,True):
                seam=copy.deepcopy(skin)
                seam.set('name','bridge_back' if flip else 'bridge')
                if flip:seam.set('face',values(np.array(faces)[:,::-1].flatten()))
                assets.append(seam)
    if refine:
        assert web and tools
        n=int(refine)
        ny,nx=5*n+1,10*n+1
        yy,xx=np.indices((ny,nx))
        v=np.stack((yy*.0115/n,xx*.0118/n,np.zeros_like(xx)),axis=2)
        uv=np.stack((xx/(10*n),yy*.0115/(n*.118)),axis=2)
        a=(yy*nx+xx)[:-1,:-1].reshape(-1,1)
        faces=(a+np.array([0,nx,1,1,nx,nx+1])).reshape(-1,3)
        for name,ff in [('peel',faces),('peel_back',faces[:,::-1])]:
            skin=ET.SubElement(assets,'skin',name=name,vertex=values(v.flatten()),material='cotton',
                               face=values(ff.flatten()),texcoord=values(uv.flatten()),rgba='.965 .953 .906 1')
            ET.SubElement(skin,'bone',body='world',bindpos='0 0 0',bindquat='1 0 0 0',
                          vertid=values(range(ny*nx)),vertweight=values([1]*(ny*nx)))
    return mj.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))
if __name__=='__main__':
    m=build()
    d=mj.MjData(m)
    mj.mj_forward(m,d)
    print(m.nq,m.ngeom,d.ncon)
    for c in d.contact[:10]:print([m.body(m.geom_bodyid[g]).name for g in c.geom],c.dist)

