"""OPENBLAS_NUM_THREADS=1 QT_QPA_PLATFORM=offscreen python -m scripts.khaju_bridge_plates [--reload]"""
from collections import Counter
from itertools import pairwise
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from core.architecture import khaju_bridge as kh, phosphor as crt
from core.architecture.io import export_mesh_artifact
from core.architecture.phosphor import render_phosphor_plate

OUT = Path('build/apprenticeship/stone-monuments-showcase')
STEM = 'khaju_bridge'
GLB = OUT/f'{STEM}.glb'


def export():
    OUT.mkdir(parents=True,exist_ok=True)
    model = kh.build()
    assert model.quality.status=='pass', [str(c)[:500] for c in model.quality.checks if c.status!='pass']
    ids = {p.id for p in model.document.placements}
    print('Compiled',len(ids),'members',flush=True)
    export_mesh_artifact(model.scene,GLB)
    return ids


def reload_mesh(expected=None):
    scene = trimesh.load_scene(GLB,process=False)
    nodes = scene.graph.nodes_geometry
    if expected is not None:
        assert set(nodes)==expected
    parts,roles = [],[]
    for node in nodes:
        transform,key = scene.graph[node]
        mesh = scene.geometry[key]
        parts.append(trimesh.transform_points(mesh.vertices,transform)[mesh.faces])
        roles.append(mesh.metadata['role'])
    owners = np.repeat(np.arange(len(nodes)),[len(p) for p in parts])
    return np.concatenate(parts),owners,np.array(roles)


def handling(survey,rows):
    stacks = [list(survey.lifts(i)) for i in kh.BAYS]
    assert tuple(map(len,stacks))==kh.BOARDS
    lifts = [p for stack in stacks for p in stack]
    keys = [p.member for p in lifts]
    assert sorted(keys)==np.flatnonzero(survey.r=='board').tolist()
    assert all(len(p.windows)==1 for p in lifts)
    windows = np.array([p.windows[0] for p in lifts])
    assert np.allclose(windows,windows[0],rtol=0,atol=kh.EPS)
    assert np.allclose([p.shift_z for p in lifts],-.05,rtol=0,atol=kh.EPS)
    keep = ~np.isin(survey.o,keys)
    opened = kh.Survey(survey.t[keep],survey.o[keep],survey.r).sluices()
    assert (opened[:,1]>0).all() and np.isclose(opened[:,0].sum(),64.032)

    # A hypothetical stone lip inside the right groove of XIV. Intrude
    # just 1 mm past the end of the *reloaded* board, above the closed stack.
    top = stacks[13][0]
    lo,hi = survey.lo[top.member],survey.hi[top.member]
    v,f = kh.strip([[(x,y,z) for y in (2.114,2.116) for z in (kh.SLOT,kh.SEAT)]
                    for x in (hi[0]-.001,hi[0]+.02)])
    jam = kh.Survey(np.concatenate((survey.t,v[f])),np.r_[survey.o,[len(survey.r)]*len(f)],
                    np.append(survey.r,'lip'))
    blocked, = jam.lifts(2)
    damaged_rows = jam.sluices()
    assert not blocked.windows and np.array_equal(rows,damaged_rows)
    result = {
        'motion':'mid-slot, vertical, then straight upstream; board only',
        'boards_extracted':len(keys), 'stacks':sum(bool(stack) for stack in stacks),
        'shift_z_m':round(float(top.shift_z),5),
        'common_underside_limits_m':windows[0].round(5).tolist(),
        'all_out_straight_m2':round(float(opened[:,0].sum()),4),
        'all_out_connected_bays':int((opened[:,1]>0).sum()),
        'XIV_2mm_lip_1mm_intrusion':{
            'max_underside_m':round(float(blocked.max_base),5),
            'withdrawal_windows_m':blocked.windows,
            'straight_m2':round(float(damaged_rows[:,0].sum()),4),
            'connected_bays':int((damaged_rows[:,1]>0).sum())}}
    plane = hi[0]-.0005
    section = intersections(survey.t,0,plane)
    lip = intersections(v[f],0,plane)
    return result,(plane,section,lip,lo,hi,top,blocked)


def measure(t,o,r):
    survey = kh.Survey(t,o,r)
    report = {'members':len(r),'triangles':len(t),'roles':dict(sorted(Counter(r).items())),
              'extent_m':np.ptp(t,axis=(0,1)).round(4).tolist(), 'vaults':survey.groins(),
              'tread_blocks':survey.apron(),'lintel_bearing_m2':survey.bearing(),
              'crossing_faults':survey.routes()}
    assert report['vaults']['chains']==444 and report['tread_blocks']==480
    assert not any(report['crossing_faults'].values()) and report['lintel_bearing_m2']==63.1856
    rows = survey.sluices()
    assert np.allclose(rows[:,0],(6-np.array(kh.BOARDS))*.464) and not rows[:,2].any()
    report['straight_area_by_bay_m2'] = rows[:,0].tolist()
    report['straight_m2'] = round(float(rows[:,0].sum()),4)
    report['connected_bays'] = int((rows[:,1]>0).sum())
    report['handling'],detail = handling(survey,rows)
    # Shift the second board of light XIV upstream by three millimetres.
    k, = np.flatnonzero((r=='board')&np.all(abs(survey.lo-[9.9,.9,-3.44])<kh.EPS,axis=1))
    shifted = t.copy()
    shifted[o==k,:,2] -= .003
    slip = kh.Survey(shifted,o,r)
    bad = slip.sluices()
    assert np.array_equal(bad[:,0],rows[:,0]) and np.flatnonzero(bad[:,2]).tolist()==[13]
    assert bad[13,2]==.2
    report['XIV_second_board_upstream_3mm'] = {
        'straight_m2':round(float(bad[:,0].sum()),4),'connected_bays':int((bad[:,1]>0).sum()),
        'hidden_connected_depth_m':float(bad[13,2])}
    # Remove a springing pier cap without taking any of the voussoirs.
    k, = np.flatnonzero((r=='pier')&np.all(abs(survey.lo-[1.74,3.27,1.32])<kh.EPS,axis=1))
    try:
        keep = o!=k
        kh.Survey(t[keep],o[keep],r).groins()
    except ValueError as exc:
        report['pier_damage'] = str(exc)
    assert report.get('pier_damage')=='lost springing'
    bands = [next(band for band in q.bands(2) if band[0]<1.<band[1]) for q in (survey,slip)]
    return report,bands,detail


def camera(eye, target, angle, **options):
    return dict(eye_override=np.array(eye),target_override=np.array(target),hfov=angle,**options)


VIEWS = {
    'exterior': ('DOWNSTREAM / THE TWO TIERS AND SPILL STEPS',
                 camera([-34,8.7,31],[-4,4.85,3],72)),
    'interior': ('LOW CROSSING / MITRED WEBS OVER THE WEIR',
                 camera([-20.37,3.64,-.23],[-8.4,3.93,.17],88,thick_edges=True)),
    'section': ('X = 11.38 M / BOARD STACK TO OUTLET',
                camera([-21,6,1.5],[11.38,4.75,1.5],48,clip_axis='x',clip_at=11.38,clip_keep='ge')),
    'roof': ('ROYAL TERRACE / OCTAGONAL LOOKOUTS',
             camera([11,28,27],[0,5.9,0],51)),
    'elevation': ('UPSTREAM / CUTWATERS AND SLUICES',
                  camera([21,53,-135],[0,4.4,0],54)),
    'sluice': ('LIGHT XIV / UPSTREAM FROM THE LOW WALK',
               camera([10.66,3.46,.89],[11.23,2.24,-3.48],81)),
    'arcade': ('UPPER CROSSING / DOWNSTREAM ARCADE',
               camera([31.5,7.49,5.05],[22.4,7.68,4.86],91)),
    'road': ('7.5 M CARRIAGEWAY / TWIN FRIEZES',
             camera([19.6,7.63,-1.21],[.2,7.94,.2],79)),
    'kiosk': ('INSIDE THE LOOKOUT / FOLDED BRICK HOOD',
              camera([2.46,7.55,6.52],[-.56,8.93,6.8],99)),
    'apron': ('DOWNSTREAM LANDING / ELEVEN DROPS TO THE RAFT',
              camera([23.9,4.3,14.8],[16.4,2.75,6.3],78)),
    'vaults': ('Z = 4.94 M / LONGITUDINAL CUT THROUGH THE UPPER GALLERY',
               camera([0,7.1,38],[0,5.92,4.94],53,clip_axis='z',clip_at=4.94)),
}


def rebate(bands):
    """Wire plan, 2 px/mm. Trace solid boundaries of the reloaded jamb, not
    an exaggerated gap. Only the right end of the board is in each window."""
    im = Image.new('RGB',(2400,1040),crt.VIEWPORT_BG)
    d = ImageDraw.Draw(im)
    for j,(_,_,width,path,(u,v,grid)) in enumerate(bands):
        panel = Image.new('RGB',(726,840),crt.VIEWPORT_BG)
        pen = ImageDraw.Draw(panel)

        def point(x,z):
            return round(240+2000*(x-12.36)),round(416+2000*(z+3.4))

        for x in range(40,726,100):
            pen.line((x,0,x,840),fill=crt.PHOSPHOR_GRID)
        for y in range(16,840,100):
            pen.line((0,y,726,y),fill=crt.PHOSPHOR_GRID)
        for i,(a,b) in enumerate(pairwise(u)):
            for k,(c,e) in enumerate(pairwise(v)):
                if grid[i,k]:
                    pen.rectangle([point(a,c),point(b,e)],outline=crt.PHOSPHOR_DIM)
        for i,k in np.argwhere(np.diff(grid,axis=0)!=0):
            pen.line([point(u[i+1],v[k]),point(u[i+1],v[k+1])],fill=crt.PHOSPHOR,width=2)
        for i,k in np.argwhere(np.diff(grid,axis=1)!=0):
            pen.line([point(u[i],v[k+1]),point(u[i+1],v[k+1])],fill=crt.PHOSPHOR,width=2)
        if path:
            # Bring the central water cell's representative inside the crop.
            centres = [point(max(12.308,.5*(u[i]+u[i+1])),.5*(v[k]+v[k+1])) for i,k in path]
            pen.line(centres,fill=crt.PHOSPHOR_HOT,width=2)
        pen.rectangle((0,0,725,839),outline=crt.PHOSPHOR_RULE)
        im.paste(panel,(42+j*1200,98))
        x = 810+j*1200
        for y,size,label in ((138,27,'XIV / Y = 1.00 M'),(230,42,'SEATED' if not j else 'WITHDRAWN'),
                             (312,55,'0 mm' if not j else '3 mm'),(483,24,'DIRECT WIDTH'),
                             (526,41,f'{width:.3f} m'),(678,24,'THROUGH ROUTE'),
                             (721,41,'OPEN' if path else 'BLOCKED'),(895,25,'100 mm')):
            d.text((x,y),label,font=crt.mono_font(size),fill=crt.PHOSPHOR if size>30 else crt.PHOSPHOR_SOFT)
        d.line((x,882,x+200,882),fill=crt.PHOSPHOR,width=3)
    return im


def intersections(triangles,axis,at):
    """Open cuts only: the plate planes run between member faces."""
    d = triangles[:,:,axis]-at
    take = (d.min(1)<0)&(d.max(1)>0)
    v,d = triangles[take].astype(float),d[take]
    edge = (d>0)!=np.roll(d>0,1,axis=1)
    a,b = v[edge],np.roll(v,1,axis=1)[edge]
    p = a+(b-a)*((at-a[:,axis])/(b[:,axis]-a[:,axis]))[:,None]
    return p.reshape(-1,2,3)


def handling_plate(plane,section,lip,lo,hi,top,blocked):
    """Cut through the last half millimetre of the right tenon. The large
    panel shows one possible extraction, the enlargement the counterexample.
    Both use identical world coordinates and undistorted scales."""
    im = Image.new('RGB',(2400,1240),crt.VIEWPORT_BG)
    d = ImageDraw.Draw(im)
    h = hi[1]-lo[1]
    a,b = top.windows[0]
    z0,z1 = lo[2]+top.shift_z,hi[2]+top.shift_z
    zc = (z0+z1)/2
    for zoom,(x0,w,scale,origin,base) in enumerate(((42,1590,156,-12.62,-.28),
                                                   (1670,688,1200,-3.696,1.554))):
        panel = Image.new('RGB',(w,1000),crt.VIEWPORT_BG)
        pen = ImageDraw.Draw(panel)

        def xy(z,y):
            return round((z-origin)*scale),round(1000-(y-base)*scale)

        spacing = .05 if zoom else .5
        for i in range(-28,1):
            x,_ = xy((i-55 if zoom else i)*spacing,0.)
            pen.line((x,0,x,1000),fill=crt.PHOSPHOR_GRID)
        for i in range(50):
            _,y = xy(0,i*spacing)
            pen.line((0,y,w,y),fill=crt.PHOSPHOR_GRID)
        for u,v in section:
            pen.line([xy(u[2],u[1]),xy(v[2],v[1])],fill=crt.PHOSPHOR,width=2)
        if zoom:
            for u,v in lip:
                pen.line([xy(u[2],u[1]),xy(v[2],v[1])],fill=crt.PHOSPHOR_HOT,width=2)
            pen.rectangle([xy(z0,blocked.max_base+h),xy(z1,blocked.max_base)],
                          outline=crt.PHOSPHOR_HOT,width=2)
            pen.text(xy(zc,blocked.max_base+.10),'STOP',font=crt.mono_font(28,'bold'),
                     fill=crt.PHOSPHOR_HOT,anchor='mm')
            pen.text(xy(zc,2.175),'2 mm LIP',font=crt.mono_font(23),fill=crt.PHOSPHOR,anchor='mm')
            pen.text(xy((lo[2]+hi[2])/2,lo[1]+.10),'AT REST',font=crt.mono_font(22),
                     fill=crt.PHOSPHOR_SOFT,anchor='mm')
            title = 'B  /  DAMAGE STUDY   +1 mm AT END'
            footer = f'MAX BASE {blocked.max_base:.3f} m   /   BLOCKED   /   50 mm GRID'
        else:
            mid = (a+b)/2
            for y in (a,b):
                for x in np.arange(-11.8,z1,.16):
                    pen.line([xy(x,y),xy(x+.08,y)],fill=crt.PHOSPHOR_SOFT,width=2)
                pen.text(xy(-11.88,y),f'{y:.3f}',font=crt.mono_font(19),anchor='rm',fill=crt.PHOSPHOR)
            route = [xy(zc,hi[1]),xy(zc,mid+.5*h),xy(-12.18,mid+.5*h)]
            pen.line(route,fill=crt.PHOSPHOR_HOT,width=3)
            x,y = route[-1]
            pen.line([(x+22,y-10),(x,y),(x+22,y+10)],fill=crt.PHOSPHOR_HOT,width=3)
            for z in (zc,-5.88,-8.85):
                pen.rectangle([xy(z+z0-zc,mid+h),xy(z+z1-zc,mid)],outline=crt.PHOSPHOR_HOT,width=2)
            pen.text(xy(-11.72,mid+.47),'UPSTREAM',font=crt.mono_font(24,'bold'),fill=crt.PHOSPHOR_HOT)
            title = f'A  /  X = {plane:.4f} m    /    UNSEAT, LIFT, WITHDRAW    /    UNDERSIDE LIMITS DASHED'
            footer = f'MID-GROOVE SHIFT {1000*top.shift_z:.0f} mm   /   RANGE {a:.4f} - {b:.4f} m   /   500 mm GRID'
        pen.rectangle((0,0,w-1,999),outline=crt.PHOSPHOR_RULE)
        im.paste(panel,(x0,99))
        d.text((x0,36),title,font=crt.mono_font(26,'bold'),fill=crt.PHOSPHOR)
        d.text((x0,1140),footer,font=crt.mono_font(21),fill=crt.PHOSPHOR_SOFT)
    return im


def cut_trace(im,triangles,clip_axis,clip_at,eye_override,target_override,hfov,**_):
    """Bring up the new section edges, absent from the uncut wireframe.
    The cut plane is entirely in front of the retained half-space."""
    p = intersections(triangles,'xyz'.index(clip_axis),clip_at).reshape(-1,3)
    right,down,forward = crt._camera_basis(eye_override,target_override)
    local = (p-eye_override)@np.column_stack((right,down,forward))
    assert (local[:,2]>0).all()
    focal = .5*im.width/np.tan(np.deg2rad(hfov*.5))
    xy = local[:,:2]*focal/local[:,2:] + (np.asarray(im.size)-1)*.5
    pen = ImageDraw.Draw(im)
    for segment in xy.reshape(-1,4):
        pen.line(tuple(segment),fill=crt.PHOSPHOR,width=2)


def check(path):
    with Image.open(path) as saved:
        a = np.asarray(saved.convert('RGB'))
        count = int((a[:,:,1]>=180).sum())
        assert count>1000 and not np.any(a[:,:,0]>a[:,:,1]) and (a.max(2)==0).any()
        return {'pixels':saved.size,'bright_pixels':count}


def main():
    ids = None if '--reload' in sys.argv else export()
    report,bands,detail = measure(*reload_mesh(ids))
    digest = hashlib.sha256(GLB.read_bytes()).hexdigest()
    receipt = OUT/f'{STEM}-export.json'
    if ids is not None:
        receipt.write_text(json.dumps(dict(quality='pass',sha256=digest,nodes_checked=len(ids)),indent=2)+'\n')
    certificate = json.loads(receipt.read_text())
    assert certificate['sha256']==digest and certificate['quality']=='pass'
    assert certificate['nodes_checked']==report['members']
    report['sha256'] = digest
    print('Reload',report,flush=True)
    plate = render_phosphor_plate(
        GLB, title='POL-E KHAJU  //  ISFAHAN',
        subtitle='SAFAVID IRAN  /  c. 1650  /  INTERPRETIVE BRICK BRIDGE AND REGULATING WEIR',
        output_path=OUT/f'{STEM}.png', command='python -m scripts.khaju_bridge_plates',
        views=list(VIEWS.values())[:4],size=(2400,1610),quality_status=certificate['quality'])
    report['plates'] = {'showcase':check(plate)}
    with Image.open(plate) as im:
        im.resize((1200,805),Image.Resampling.LANCZOS).save(OUT/f'{STEM}-preview.png')
    model = crt.load_geometry(GLB)
    assert (model.member_count,model.face_count)==(report['members'],report['triangles'])
    views = dict(VIEWS,rebate=('XIV / RIGHT GROOVE AT 2 PX PER MM',{}),
                 handling=('XIV / STOPBOARD EXTRACTION ENVELOPE',{}))
    for i,(name,(title,options)) in enumerate(views.items(),1):
        if name=='rebate':
            im = rebate(bands)
        elif name=='handling':
            im = handling_plate(*detail)
        else:
            w,h = (2400,730) if name=='elevation' else (1680,1050)
            im = crt.render_phosphor_view(model,w,h,**options)
            if 'clip_axis' in options:
                cut_trace(im,model.triangles,**options)
        w,h = im.size
        hud = Image.new('RGB',(w,h+66),crt.VIEWPORT_BG)
        hud.paste(im,(0,66))
        d = ImageDraw.Draw(hud)
        d.line((12,61,w-12,61),fill=crt.PHOSPHOR_RULE)
        d.text((18,18),f'{i:02}  //  KHAJU  /  {title}',font=crt.mono_font(21,'bold'),fill=crt.PHOSPHOR)
        d.text((w-18,24),f'{model.member_count:,} MEMBERS  /  {model.face_count:,} TRIS  /  QUALITY PASS',
               font=crt.mono_font(16),fill=crt.PHOSPHOR_SOFT,anchor='ra')
        path = OUT/f'{STEM}-{name}.png'
        hud.save(path)
        report['plates'][name] = check(path)
        print(name,report['plates'][name],flush=True)
    (OUT/f'{STEM}-reload.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()
