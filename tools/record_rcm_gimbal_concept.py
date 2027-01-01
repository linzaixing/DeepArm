"""Simulate an independent three-axis tip-centred wrist concept, apart from the stock robot."""

import argparse
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from record_rcm_wide import Geometry, axis_metrics, build_arm, half_stages, render


def model_at_half_height():
    original = build_arm()
    geo = Geometry(original)
    pivot, _ = half_stages(geo)
    # The concept is independently bench mounted, not a checked DeepArm attachment.
    root = ET.Element('mujoco', model='Independent tip-centred wrist proof of concept')
    ET.SubElement(root,'option', timestep='.002', integrator='implicitfast', gravity='0 0 -9.81')
    ET.SubElement(ET.SubElement(root,'visual'),'global',offwidth='720',offheight='540')
    world = ET.SubElement(root,'worldbody')
    asset = ET.SubElement(root,'asset')
    ET.SubElement(asset,'texture',name='tiles',type='2d',builtin='checker',width='128',height='128',
                  rgb1='.16 .20 .24',rgb2='.20 .25 .29')
    ET.SubElement(asset,'material',name='tiled',texture='tiles',texrepeat='10 10')
    ET.SubElement(world,'geom', name='floor',type='plane',size='1 1 .05',material='tiled')
    ET.SubElement(world,'light',pos='0 -1 1.4',dir='0 .2 -1')
    support=ET.SubElement(world,'body',name='concept_fixture')
    ET.SubElement(support,'geom',name='offset_support',type='capsule',fromto='.22 -.26 .01 .22 -.26 .42',size='.022',rgba='.32 .39 .45 1')
    # Rim connects to the fixed bracket; the three moving rings are concentric
    # and have distinct radii to keep their swept volumes separated.
    ET.SubElement(support,'geom',name='fixed_stub',type='capsule',
                  fromto=f'.22 -.26 {pivot[2]} .123 -.26 {pivot[2]}',size='.012',rgba='.32 .39 .45 1')
    axes = '0 0 1','0 1 0','1 0 0'
    sequence = ('Z','Y','X')
    colours = '.12 .67 .86 1','.99 .65 .18 1','.49 .88 .66 1'
    for i,(label,axis,colour) in enumerate(zip(sequence,axes,colours,strict=True)):
        support = ET.SubElement(support,'body',name='gimbal_'+label,
                                pos=' '.join(map(str,pivot)) if i==0 else '0 0 0')
        ET.SubElement(support,'joint',name='ring_'+label,type='hinge',axis=axis,
                      range='-185 185',damping='.12',armature='.004')
        radius = (.107,.077,.047)[i]
        for j in range(32):
            a,b=np.arange(j,j+2)*2*np.pi/32
            def p(t):
                x,y=radius*np.cos(t),radius*np.sin(t)
                return (x,y,0.) if i==0 else (x,0.,y) if i==1 else (0.,x,y)
            ET.SubElement(support,'geom', name=f'{label}_{j}',type='capsule',
                          fromto=' '.join(map(str,(*p(a),*p(b)))),size='.0035',mass='.002',rgba=colour)
    ET.SubElement(support,'site',name='fixed_tip',size='.004',rgba='1 1 1 1')
    ET.SubElement(support,'geom',name='tool_marker',type='capsule',fromto='0 0 0 .018 .014 .025',
                  size='.003',mass='.01',rgba='.8 .85 .95 1')
    act=ET.SubElement(root,'actuator')
    for label in sequence:
        ET.SubElement(act,'position',name='drive_'+label,joint='ring_'+label,kp='80',kv='5')
    model=mj.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))

    def view():
        cam=mj.MjvCamera()
        cam.lookat[:]=[.034,pivot[1],.36]
        cam.distance=.66
        cam.azimuth=139
        cam.elevation=-24
        return cam,mj.MjvOption()

    return SimpleNamespace(model=model,camera_view=view),pivot


def simulate(arm,pivot):
    m,d=arm.model,mj.MjData(arm.model)
    site=m.site('fixed_tip').id
    mj.mj_forward(m,d)
    frames,stages=[],[]
    for axis,label in enumerate('XYZ'):
        index=m.actuator('drive_'+label).id
        for degrees,name in ((180.,'180 DEG'),(0.,'RETURN')):
            rot=[d.site_xmat[site].reshape(3,3).copy()]
            start=d.ctrl[index]
            desired=np.deg2rad(degrees)
            minimum=0.
            samples=[]
            for k in range(1,556):
                u=min(1.,k/475.)
                d.ctrl[index]=start+(desired-start)*u**3*(10-15*u+6*u*u)
                for _ in range(5):
                    mj.mj_step(m,d)
                    minimum=min(minimum,min((c.dist for c in d.contact),default=0.))
                mj.mj_forward(m,d)
                p=d.site_xpos[site].copy()
                drift=1000*float(np.linalg.norm(p-pivot))
                rot.append(d.site_xmat[site].reshape(3,3).copy())
                samples.append((d.time,d.qpos.copy(),p,drift))
            angle,off=axis_metrics(np.asarray(rot),axis)
            assert abs(abs(angle[-1])-180.)<.25 and max(off)<.25 and minimum>=-1e-6, (
                label,name,float(angle[-1]),float(max(off)),minimum)
            title=f'CONCEPT / WORLD {label} / {name}'
            stages.append({'label':title,'end_deg':float(angle[-1]),'max_off_axis_deg':float(max(off)),
                           'max_drift_mm':max(x[3] for x in samples),'minimum_contact_distance_m':float(minimum)})
            frames.extend((t,q,p,mm,float(deg),title,minimum) for (t,q,p,mm),deg in zip(samples,angle[1:],strict=True))
    return frames,{'pivot_m':pivot.tolist(),'simulation_s':float(d.time),'stages':stages,
                   'max_drift_mm':max(x[3] for x in frames),
                   'scope':'Independent direct-drive gimbal on fixed test fixture. No DeepArm mount, hardware compatibility or load validated.'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(exist_ok=True)
    arm,pivot=model_at_half_height()
    frames,proof=simulate(arm,pivot)
    (args.output/'metrics.json').write_text(json.dumps(proof,indent=2,allow_nan=False)+'\n')
    print(json.dumps(proof,indent=2,allow_nan=False),flush=True)
    render(arm,pivot,frames,proof,args.output,concept=True)
    subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-n','-i',str(args.output/'RCM-180-Gimbal-Concept.mp4'),
                    '-filter_complex_threads','1','-filter_complex',
                    'fps=8,scale=640:-2,split[a][b];[a]palettegen=max_colors=96[p];[b][p]paletteuse=dither=bayer',
                    '-loop','0',str(args.output/'RCM-180-Gimbal-Concept.gif')],check=True)


if __name__=='__main__':
    main()
