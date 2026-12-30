"""OPENBLAS_NUM_THREADS=1 QT_QPA_PLATFORM=offscreen python -m scripts.ur_ziggurat_plates [--reload]"""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from core.architecture import projection, ur_ziggurat as ur
from core.architecture.io import export_mesh_artifact
from core.architecture.section import _contours

OUT = Path('build/apprenticeship/stone-monuments-showcase')
STEM = 'ur_ziggurat'
GLB = OUT / f'{STEM}.glb'


def export():
    OUT.mkdir(parents=True, exist_ok=True)
    model = ur.build()
    assert model.quality.status=='pass', [str(c)[:320] for c in model.quality.checks if c.status!='pass']
    names = {p.id for p in model.document.placements}
    print('Compiling',len(names),'members',flush=True)
    export_mesh_artifact(model.scene,GLB)
    return names


def reload_mesh(expected=None):
    scene = trimesh.load_scene(GLB,process=False)
    nodes = scene.graph.nodes_geometry
    if expected is not None:
        assert set(nodes)==expected
    parts,roles,colors = [],[],[]
    for node in nodes:
        transform,key = scene.graph[node]
        mesh = scene.geometry[key]
        parts.append(trimesh.transform_points(mesh.vertices,transform)[mesh.faces])
        roles.append(mesh.metadata['role'])
        colors.append(mesh.metadata['color'][:3])
    owners = np.repeat(np.arange(len(nodes)),[len(p) for p in parts])
    return np.concatenate(parts),owners,np.array(roles),np.array(colors)


def survey(tri,owners,roles):
    s = ur.Survey(tri)
    report = {'members':len(roles),'triangles':len(tri),'roles':dict(sorted(Counter(roles).items())),
              'tower_and_door':ur.joints(tri,owners,roles), 'ports':s.ports(owners,roles),
              'runoff_chases':s.chases()}
    ports = report['ports']
    assert not ports['gauge_blocked'] and not ports['centre_ray_blocked'] and ports['ports']==280
    assert all(c['min_recess_m']>.42 for c in report['runoff_chases'])
    paths = {}
    for name in ('NW','axial','SE','high','return_NW','return_SE'):
        checked = 0
        for offset in (-.40,0,.40):
            points = list(ur.passage(name,offset))
            assert not list(s.route(points)), (name,offset)
            checked += len(points)
        dy = np.diff(np.array(points)[:,2])
        assert np.max(abs(dy))<.19
        paths[name] = {'bearing_and_2m_clearance_samples':checked,'risers':int((abs(dy)>.01).sum()),
                       'max_rise_m':round(float(abs(dy).max()),5),'end_above_court_m':points[-1][2]}
    report['paths'] = paths
    report['samples'] = sum(p['bearing_and_2m_clearance_samples'] for p in paths.values())
    # Measure grade from two adjacent changes of surface, without riser tags.
    def floor(z):
        y = s.ray(0,.117,2,z)[0]
        return y[y<17.5].max()-ur.COURT
    a,b = floor(18.91),floor(15.29)
    report['second_stage'] = {'cross_landing_m':round(float(a),5),'upper_landing_m':round(float(b),5),
                              'rise_over_3.4m':round(float(b-a),5),
                              'overshoot_if_prolonged_to_5m':round(float((b-a)*1.6/3.4),5)}
    # Damage scenario: one 20 mm wide fragment in the back of a 300 mm hole.
    chip = trimesh.creation.box(extents=[.02,.08,.03])
    chip.apply_translation([.105,ur.COURT+1.3,-15.7])
    damaged = ur.Survey(np.concatenate((tri,chip.triangles)))
    test = damaged.ports(np.r_[owners,np.full(len(chip.faces),len(roles))],np.append(roles,'debris'))
    report['buried_chip'] = {k:test[k] for k in ('centre_ray_blocked','gauge_blocked')}
    assert not test['centre_ray_blocked'] and test['gauge_blocked']==[(0,0.,1.2)]
    return report


PAPER,GOLD,INK = (251,233,191),(243,177,81),(18,38,52)
WIDE,PANEL = (2240,1070),(1440,960)


def axes(out):
    n = trimesh.unitize(out)
    u = trimesh.unitize(np.cross([0,1,0],n))
    return np.column_stack((u,np.cross(n,u),n))


class Studio:
    """CPU sun map, pinhole and cut-plane cameras, with two-tone section ink."""
    def __init__(self,tri,owners,roles,colors):
        self.raw,self.members,self.roles = tri,owners,roles
        self.colors = colors.astype(float)
        # Internal faces are not part of the photograph; keep all for the cut.
        key = np.sort(np.ascontiguousarray(tri,'f').view('V12').reshape(-1,3),axis=1)
        _,idx,n = np.unique(key.view('V36'),return_index=True,return_counts=True)
        keep = np.sort(idx[n==1])
        self.tri,self.owner = tri[keep],owners[keep]
        self.normal,valid = trimesh.triangles.normals(self.tri)
        assert valid.all()
        self.sun = axes([.75,.96,.43])
        lit = self.tri[self.normal@self.sun[:,2]>0]@self.sun*37
        self.start = lit.min((0,1))-[8,8,0]
        lit -= self.start
        w,h = np.ceil(lit.max((0,1))[:2]).astype(int)+9
        self.shadow,_ = projection.raster(lit,w,h)

    def shade(self,depth,ids,source,basis,origin,scale,focal=None):
        h,w = depth.shape
        y,x = np.nonzero(ids>=0)
        z = depth[y,x]
        faces = source[ids[y,x]]
        if focal:
            ray = np.column_stack(((x-(w-1)/2)*z/focal,((h-1)/2-y)*z/focal,-z))
        else:
            ray = np.column_stack((x-w/2,h/2-y,z))/scale
        p = ray@basis.T+origin
        uv = p@self.sun*37-self.start
        u,v = uv[:,:2].astype(int).T
        beam = np.zeros(len(z))
        for a,b in ((0,0),(1,0),(0,1),(1,1)):
            beam += .25*(uv[:,2]+2.55>=self.shadow[v+b,u+a])
        normal = self.normal[faces]
        beam *= np.maximum(normal@self.sun[:,2],0)
        part = self.owner[faces]
        role = self.roles[part]
        # Raking sunlight, blue shade and warm bounce through the shrine door.
        field = .62+.15*normal[:,1]+.12*(normal@[-.6,.15,.47])
        light = field[:,None]*[.90,1.10,1.45]+beam[:,None]*[1.15,1.03,.68]
        cella = (abs(p[:,0])<6.51)&(p[:,1]>19.95)&(p[:,2]>-2.51)&(p[:,2]<5.01)
        tower = (abs(p[:,0])<3.26)&(p[:,1]>12.39)&(abs(p[:,2]-ur.GATE)<3.26)
        light += ((.30+.28*(normal@[.4,-.35,.75]))*(cella|tower))[:,None]*[1.22,.94,.78]
        light[role=='lapis'] *= [1.,1.34,1.65]
        light[np.isin(role,['arch','shell','sun'])] *= [1.48,1.39,1.09]
        light[role=='cella'] *= [1.16,1.30,1.34]
        light[cella & (role=='sun')] = [1.56,1.14,.68]
        # In the section illuminate the exposed return of each bore in cyan.
        # Select the actual side walls left by the cut, not painted slots.
        if not focal:
            bore = (abs(p[:,0]+.15)<.0001)&(p[:,2]<-15)&(normal[:,0]>.99)
            light[bore] = [.41,1.98,3.28]
        light[role=='chase'] *= .51
        light[role=='lip'] *= 1.18
        # Fine bands parallel to the beds: gang courses, not one giant brick.
        band = np.isin(role,['jacket','rib','cheek','bastion','pier','reveal','cella'])
        joint = (np.remainder((p[:,1]-ur.COURT)*12.5,.99999)<.095)&(abs(normal[:,1])<.35)
        light[band&joint] *= .89
        m = np.full_like(ids,-1)
        m[y,x] = part
        d = np.where(ids>=0,-depth if focal else depth/scale,-1.e3)
        ink = np.ones_like(d)
        for axis in (0,1):
            ink -= .17*(m!=np.roll(m,1,axis))
            for k in (-18,-5,-2,2,5,18):
                ink -= .049*np.clip((np.roll(d,k,axis)-d)*5,0,1)
        sky = np.linspace([20,94,132] if focal else PAPER,PAPER,h)
        rgb = np.broadcast_to(sky[:,None],(h,w,3)).astype(np.uint8)
        rgb[y,x] = (self.colors[part]*light*ink[y,x,None]).clip(0,255)
        return Image.fromarray(rgb)

    def camera(self,eye,target,angle,size=PANEL):
        w,h = size
        eye = np.array(eye)
        basis = axes(eye-target)
        source = np.flatnonzero(np.einsum('ij,ij->i',self.normal,eye-self.tri[:,0])>1.e-7)
        depth,ids = projection.perspective(self.tri[source],eye,target,w,h,hfov=angle,near=.11)
        return self.shade(depth,ids,source,basis,eye,1,w/2/np.tan(np.deg2rad(angle/2)))

    def section(self,out,centre,span,size=WIDE):
        w,h = size
        basis = axes(out)
        scale = w/span
        source = np.flatnonzero(self.normal@basis[:,2]>1.e-7)
        tri = self.tri[source]
        cut = centre[0]
        tri[:,:,0] = cut-tri[:,:,0]
        tri,index = projection._clip_near(tri[:,:,[2,1,0]],0)
        tri = tri[:,:,[2,1,0]]
        tri[:,:,0] = cut-tri[:,:,0]
        screen = (tri-centre)@basis*[scale,-scale,scale]+[w/2,h/2,0]
        depth,ids = projection.raster(screen,w,h)
        im = self.shade(depth,ids,source[index],basis,centre,scale)
        draw = ImageDraw.Draw(im)
        xx = self.raw[:,:,0]
        crossing = (xx.min(1)<cut)&(xx.max(1)>cut)
        colors = {'mud':'#423449','foot':'#9e473a','rib':'#e16030','jacket':'#ca532c',
                  'court':'#80513b','tread':'#ffb548','paver':'#f29b49','corbel':'#b64c33',
                  'lip':'#f29b49','arch':'#ffce7b','cupola':'#db6634','cella':'#ad482e'}
        for i in np.unique(self.members[crossing]):
            a,b = self.members.searchsorted([i,i+1])
            pts = self.raw[a:b].reshape(-1,3)
            mesh = trimesh.Trimesh(pts,np.arange(len(pts)).reshape(-1,3),process=False)
            for loop in _contours(mesh,0,cut,2,1):
                xy = (np.array(loop)-centre[[2,1]])@basis[[2,1],:2]*[scale,-scale]+[w/2,h/2]
                draw.polygon(tuple(xy.ravel()),fill=colors.get(self.roles[i],INK),outline=INK)
        return im


def views(p):
    return [
        ('exterior','THE THREE ASCENTS    /    ANGLE BASTIONS, GATE AND UPPER TERRACES',
         lambda: p.camera([68,37,108],[7,10.25,16],50,WIDE)),
        ('stair','NORTHEAST    /    96 RISERS TO THE GATE',
         lambda: p.camera([1.4,2.25,59],[0,12.2,27],77)),
        ('batter','OPEN DRAIN CHASE    /    SOUTHEAST',
         lambda: p.camera([38.5,6.3,-19],[29.4,6,-10],79)),
        ('gate','FOUR ARCHES BENEATH THE EYE',
         lambda: p.camera([.26,13.98,26.9],[0,16.94,24.35],112)),
        ('shrine','FINAL FLIGHT    /    GROOVED FRONT',
         lambda: p.camera([5.8,21.9,21.5],[0,24.4,3.2],74)),
        ('interior','THE CORBELLED CELLA    /    MOON EMBLEM',
         lambda: p.camera([.33,21.6,4.77],[0,23.41,-1.4],104)),
        ('bores','BACK WALL    /    WEEP HOLE RETURNS IN CYAN',
         lambda: p.section([1,.08,-.42],np.array([.063,6.1,-17]),19,PANEL)),
        ('section','AXIAL SECTION    /    COURT  +0      CIRCUIT  +11      GATE  +12      CROSS-LANDING  +14.2      SECOND  +16.7      SUMMIT  +19.6 M',
         lambda: p.section([1,.076,0],np.array([.063,15.55,17]),86)),
    ]


def main():
    nodes = None if '--reload' in sys.argv else export()
    scene = reload_mesh(nodes)
    report = survey(*scene[:3])
    print(report['ports'],flush=True)
    studio = Studio(*scene)
    sheet = Image.new('RGB',(2240,4770),INK)
    draw = ImageDraw.Draw(sheet)
    draw.text((32,16),'UR    /    THE MOUNTAIN OF NANNA',fill=PAPER,font_size=54)
    draw.text((2204,35),'SOUTHERN IRAQ     /     UR III     /     RESTORATION HYPOTHESIS',
              anchor='ra',font_size=26,fill=GOLD)
    y = 99
    report['plates'] = {}
    for k,(name,label,render) in enumerate(views(studio)):
        im = render()
        path = OUT/f'{STEM}-{name}.png'
        im.save(path)
        with Image.open(path) as saved:
            saved.verify()
        data = np.asarray(im)
        assert data.std()>18 and len(np.unique(data[:,:,0]))>45
        report['plates'][name] = im.size
        print(name,im.size,flush=True)
        if im.size==PANEL:
            im = im.resize((1120,747),Image.Resampling.LANCZOS)
        x = 0 if k%2 or im.size==WIDE else 1120
        sheet.paste(im,(x,y))
        draw.text((x+25,y+im.height+15),f'0{k+1}     {label}',fill=PAPER,font_size=22)
        if x or im.size==WIDE:
            y += im.height+57
    sheet.save(OUT/f'{STEM}.png')
    sheet.resize((980,2087),Image.Resampling.LANCZOS).save(OUT/f'{STEM}-preview.png')
    (OUT/f'{STEM}-reload.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()
