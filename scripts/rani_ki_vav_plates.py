"""OPENBLAS_NUM_THREADS=1 python -m scripts.rani_ki_vav_plates [--reload]"""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from core.architecture import projection, rani_ki_vav as vav
from core.architecture.io import export_mesh_artifact
from core.architecture.section import _contours

OUT = Path('build/apprenticeship/stone-monuments-showcase')
STEM = 'rani_ki_vav'
GLB = OUT / f'{STEM}.glb'


def export():
    OUT.mkdir(parents=True, exist_ok=True)
    model = vav.build()
    assert model.quality.status=='pass', [str(c)[:320] for c in model.quality.checks if c.status!='pass']
    print('Compiling',len(model.document.placements),'members',flush=True)
    export_mesh_artifact(model.scene,GLB)
    return {p.id for p in model.document.placements}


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
        colors.append(mesh.metadata['color'])
    owners = np.repeat(np.arange(len(nodes)),[len(p) for p in parts])
    return np.concatenate(parts),owners,np.array(roles),np.array(colors)


def survey(tri,owners,roles):
    report = {'members':len(roles),'triangles':len(tri),'roles':dict(sorted(Counter(roles).items()))}
    report.update(vav.bearings(tri,owners,roles), sump=vav.reservoir(tri,owners,roles))
    walk = [vav.walk(tri,owners,roles,list(vav.path(i))) for i in (-1,1)]
    for h,c in walk:
        assert c.all() and abs(np.diff(h)).max()<.19
        assert np.count_nonzero(np.diff(h)<-.1)==126
    axial,clear = vav.walk(tri,owners,roles,list(vav.path(1,axial=True)))
    assert clear.all()
    report['descent'] = {'samples':sum(len(h) for h,_ in walk),'clear_m':2,
                         'lateral_risers':126,'max_riser_m':round(float(abs(np.diff(h)).max()),5),
                         'axial_max_drop_m':round(float(abs(np.diff(axial)).max()),5),
                         'axial_drops_over_20cm':int((np.diff(axial)<-.2).sum())}
    def openings(t):
        return [list(vav.ports(t,z)) for z in (-.54,-.27,.02,.27,.54)]
    windows = openings(tri)
    assert len(windows[2])==7 and all(abs(row[0][0]-vav.BED)<vav.EPS for row in windows)
    report['openings_m_above_base_zero'] = np.round(windows[2],5).tolist()
    # A second geometry, not painted on the plate: bury the low inlet in silt.
    silt = vav.box(60.5,61,vav.BED,vav.BED+.85,-1.6,1.6).triangles
    report['rising_water'] = {}
    for name,rows in [('open',windows),('silt_85cm',openings(np.concatenate([tri,silt])))]:
        sill = min(row[0][0] for row in rows)
        cases = []
        for d in (-1,.45,1,3,4,9,14,20):
            data = [vav.stage(h,c,sill,vav.BED+d) for h,c in walk]
            assert data[0]==data[1]
            cases.append({'head_above_kund_m':d,**data[0]})
        report['rising_water'][name] = {'sill_m':round(float(sill),5),'per_path':cases}
    return report


PAPER = (255,238,207)
INK = (36,24,40)
GOLD = (255,185,83)
WIDE, PANEL = (2160,1000),(1500,1000)


def axes(out):
    n = trimesh.unitize(out)
    u = trimesh.unitize(np.cross([0,1,0],n))
    return np.column_stack((u,np.cross(n,u),n))


class Studio:
    """A limestone-coloured page, a high sun, and cool light from the shaft."""
    def __init__(self,tri,owners,roles,colors):
        self.raw,self.members,self.roles = tri,owners,roles
        self.colors = colors.astype(float)
        # Remove paired internal faces for photography only, not for sections.
        key = np.sort(np.ascontiguousarray(tri,'f').view('V12').reshape(-1,3),axis=1)
        _,i,n = np.unique(key.view('V36'),return_index=True,return_counts=True)
        keep = np.sort(i[n==1])
        self.tri,self.owner = tri[keep],owners[keep]
        self.normal,valid = trimesh.triangles.normals(self.tri)
        assert valid.all()
        self.sun = axes([-.195,1,.225])
        sun = self.tri[self.normal@self.sun[:,2]>0]@self.sun*43
        self.start = sun.min((0,1))-[6,6,0]
        sun -= self.start
        w,h = np.ceil(sun.max((0,1))[:2]).astype(int)+7
        self.shadow,_ = projection.raster(sun,w,h)

    def shade(self, depth, ids, source, basis, origin, scale, focal=None, water=None):
        h,w = depth.shape
        hit = ids>=0
        y,x = np.nonzero(hit)
        z = depth[hit]
        faces = source[ids[hit]]
        part = self.owner[faces]
        if focal:
            pos = np.column_stack(((x-(w-1)/2)*z/focal,((h-1)/2-y)*z/focal,-z))
        else:
            pos = np.column_stack((x-w/2,h/2-y,z))/scale
        world = pos@basis.T+origin
        sun = world@self.sun*43-self.start
        u,v = sun[:,:2].astype(int).T
        beam = np.zeros(len(z))
        for a,b in ((0,0),(1,0),(0,1),(1,1)):
            beam += .25*(sun[:,2]+2.4>=self.shadow[v+b,u+a])
        n = self.normal[faces]
        beam *= (n@self.sun[:,2]).clip(0,1)
        down = np.clip((vav.GRADE-world[:,1])/18,0,1)
        # Diffracted light from the open courts and warm bounce off the opposite wall.
        ambient = .62+.14*n[:,1]+.18*(n@[-.71,.23,.62])
        light = ambient[:,None]*[.95,1.01,1.18]+beam[:,None]*[.84,.79,.51]
        light += down[:,None]*[.01,.13,.24]
        role = self.roles[part]
        light[role=='recess'] *= .60
        light[np.isin(role,['bead','relief','spire','capital'])] *= 1.25
        light[role=='turret'] *= 1.14
        # Depth discontinuities and joints catch ink; avoid darkening coplanar triangles.
        m = np.full_like(ids,-1)
        m[hit] = part
        d = np.where(hit,-depth if focal else depth/scale,-1.e3)
        ink = np.ones_like(d)
        for axis in (0,1):
            ink -= .23*(m!=np.roll(m,1,axis))
            for k in (-15,-4,4,15):
                ink -= .055*np.clip((np.roll(d,k,axis)-d)*4,0,1)
        color = self.colors[part]*light*ink[hit,None]
        if water is not None:
            # Only tint rays reaching below the chosen stage. With the eye
            # above the surface the first solid limits the water column.
            wet = world[:,1]<water-1.e-4
            t = np.exp(-.83*(water-world[wet,1]))[:,None]
            color[wet] = color[wet]*t*[.16,.54,.66]+[8,72,91]+t*[19,43,37]
        bg = np.linspace((62,141,174) if focal else PAPER,PAPER,h)
        rgb = np.broadcast_to(bg[:,None],(h,w,3)).astype(np.uint8)
        rgb[hit] = color.clip(0,255)
        return Image.fromarray(rgb)

    def camera(self,eye,target,angle,water=None,size=PANEL):
        w,h = size
        eye = np.array(eye)
        basis = axes(eye-target)
        facing = np.einsum('ij,ij->i',self.normal,eye-self.tri[:,0])>1.e-7
        source = np.flatnonzero(facing)
        depth,ids = projection.perspective(self.tri[source],eye,target,w,h,hfov=angle,near=.12)
        return self.shade(depth,ids,source,basis,eye,1,w/2/np.tan(np.deg2rad(angle/2)),water)

    def ortho(self,out,centre,span,cut=None,water=None):
        w,h = WIDE
        basis = axes(out)
        scale = w/span
        source = np.flatnonzero(self.normal@basis[:,2]>1.e-7)
        tri = self.tri[source]
        if cut is not None:
            tri[:,:,2] = cut-tri[:,:,2]
            tri,index = projection._clip_near(tri,0)
            source = source[index]
            tri[:,:,2] = cut-tri[:,:,2]
        screen = (tri-centre)@basis*[scale,-scale,scale]+[w/2,h/2,0]
        depth,ids = projection.raster(screen,w,h)
        im = self.shade(depth,ids,source,basis,centre,scale,water=water)
        if cut is not None:
            draw = ImageDraw.Draw(im)
            z = self.raw[:,:,2]
            crossing = (z.min(1)<cut)&(z.max(1)>cut)
            for i in np.unique(self.members[crossing]):
                a,b = self.members.searchsorted([i,i+1])
                t = self.raw[a:b].reshape(-1,3)
                m = trimesh.Trimesh(t,np.arange(len(t)).reshape(-1,3),process=False)
                role = self.roles[i]
                color = {'fill':'#412839','back':'#66333b','tail':'#743440','liner':'#ba512f',
                         'lintel':'#ae4125','slab':'#db6831','turret':'#faaf48','tread':'#faaf48'}.get(role,INK)
                for loop in _contours(m,2,cut,0,1):
                    xy = (np.array(loop)-centre[:2])@basis[:2,:2]*[scale,-scale]+[w/2,h/2]
                    draw.polygon(tuple(xy.ravel()),fill=color,outline=INK)
        return im


def main():
    nodes = None if '--reload' in sys.argv else export()
    scene = reload_mesh(nodes)
    report = survey(*scene[:3])
    print(report['descent'],flush=True)
    p = Studio(*scene)
    views = [
        ('exterior','EAST TO WEST    /    THE TORANA, FOUR MANDAPAS AND THE FLAT-FRONTED WELL',
         lambda: p.ortho([.12,2.7,1],[35,29.6,0],78)),
        ('entrance','THE CROWNING GATE',lambda: p.camera([-5.2,32.44,1.85],[0,32.95,0],85)),
        ('steps','TURN AT THE HIGH RISERS',lambda: p.camera([30.72,19.01,.19],[34,14.81,0],104)),
        ('interior','PAVILION II    /    THROUGH THE BRACKETS',
         lambda: p.camera([26.86,18.65,4.05],[28.8,18.94,-1.1],95)),
        ('niches','SUNK RELIEFS    /    TERRACE IV',
         lambda: p.camera([24.45,19.08,-4.49],[22.9,18.95,-7.32],87)),
        ('tank','KUND    /    HEAD +0.45 M',
         lambda: p.camera([49.57,9.33,.13],[55,8.46,0],93,vav.BED+.45)),
        ('shaft','THE DRAWING LEDGE    /    HEAD +4 M',
         lambda: p.camera([62.9,29.24,.3],[67.25,21.36,0],89,vav.BED+4)),
        ('section','SECTION    /    SEVEN LEVELS    /    9 M ABOVE THE TANK BED    /    THE INTAKE REMAINS SUBMERGED',
         lambda: p.ortho([0,.07,1],[35,17.75,.19],80,.19,vav.BED+9)),
    ]
    sheet = Image.new('RGB',(2160,4540),INK)
    draw = ImageDraw.Draw(sheet)
    draw.text((32,18),'PATAN    /    RANI-KI-VAV',fill=PAPER,font_size=56)
    draw.text((2125,34),'CHAULUKYA GUJARAT     /     RECONSTRUCTION STUDY     /     292 PILLARS',
              anchor='ra',font_size=25,fill=GOLD)
    y = 100
    report['plates'] = {}
    for i,(name,label,render) in enumerate(views):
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
            im = im.resize((1080,720),Image.Resampling.LANCZOS)
        x = 0 if i%2 or im.size==WIDE else 1080
        sheet.paste(im,(x,y))
        draw.text((x+22,y+im.height+14),f'0{i+1}      {label}',fill=PAPER,font_size=22)
        if x or im.size==WIDE:
            y += im.height+56
    sheet.save(OUT/f'{STEM}.png')
    sheet.resize((900,1892),Image.Resampling.LANCZOS).save(OUT/f'{STEM}-preview.png')
    (OUT/f'{STEM}-reload.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()
