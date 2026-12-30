"""OPENBLAS_NUM_THREADS=1 python -m scripts.rome_palazzetto_plates [--reload]"""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from core.architecture import projection
from core.architecture.io import export_mesh_artifact
from core.architecture.rome_palazzetto import (
    COURT_ANGLE, build, eyes, obscured, route, survey, yaw,
)
from core.architecture.section import _contours
from core.architecture.stone_routes import blocked

OUT = Path('build/apprenticeship/stone-monuments-showcase')
STEM = 'rome_palazzetto'
GLB = OUT / f'{STEM}.glb'


def export():
    OUT.mkdir(parents=True, exist_ok=True)
    model = build()
    assert model.quality.status == 'pass', [c for c in model.quality.checks if c.status != 'pass']
    export_mesh_artifact(model.scene, GLB)
    return {p.id for p in model.document.placements}


def reload_mesh(expected=None):
    scene = trimesh.load_scene(GLB, process=False)
    nodes = scene.graph.nodes_geometry
    if expected is not None:
        assert set(nodes) == expected
    parts, roles, colors = [], [], []
    for name in nodes:
        transform,key = scene.graph[name]
        mesh = scene.geometry[key]
        parts.append(trimesh.transform_points(mesh.vertices, transform)[mesh.faces])
        roles.append(mesh.metadata['role'])
        colors.append(mesh.metadata['color'])
    tri,roles = np.concatenate(parts),np.asarray(roles)
    owners = np.repeat(np.arange(len(nodes)),[len(p) for p in parts])
    report = {'members':len(nodes), 'triangles':len(tri), 'roles':dict(sorted(Counter(roles).items()))}
    report.update(survey(tri, owners, roles))
    samples = list(route())
    failures = list(blocked(tri, samples))
    assert not failures, failures[:3]
    report.update(walk_samples=len(samples), blocked=len(failures))
    seats = eyes(tri, owners, roles)
    lost = obscured(tri, seats)
    # Counterfactual: rotate only the game equipment back to world X, keeping
    # all other obstructions. Nothing in this copy is used for the plates.
    movable = np.isin(roles[owners], ['post','basket','board','court','paint'])
    other = tri.copy()
    other[movable] = tri[movable] @ yaw(-COURT_ANGLE)
    report['centre_mark'] = {
        'eye_m_over_tread':1.16, 'target_m_over_slab':.06, 'seats':len(seats),
        'blocked_axial_opaque':int(obscured(other,seats).sum()),
        'blocked_as_built_opaque':int(lost.sum()),
        'blocked_excluding_glass_backboards':int(obscured(tri[roles[owners]!='board'],seats).sum()),
    }
    print(report,flush=True)
    return tri,owners,roles,np.asarray(colors),report


PAPER = (250,243,219)
BLUE = (14,43,61)
GOLD = (251,182,78)
WIDE, PANEL = (2160,900),(1620,1080)


def axes(out):
    n = trimesh.unitize(out)
    up = (0,1,0) if abs(n[1])<.9999 else (0,0,-1)
    u = trimesh.unitize(np.cross(up,n))
    return np.column_stack((u,np.cross(n,u),n))


class Studio:
    """GLB only. Parallel sun through the glazing, reflected light under the cap."""
    def __init__(self, tri, owners, roles, colors):
        self.raw,self.members,self.roles = tri,owners,roles
        # Hide exactly paired internal faces, after (not during) the survey.
        keys = np.ascontiguousarray(tri,dtype=np.float32).view('V12').reshape(-1,3)
        _,idx,n = np.unique(np.sort(keys,axis=1).view('V36'),return_index=True,return_counts=True)
        keep = np.sort(idx[n==1])
        self.tri,self.owner = tri[keep],owners[keep]
        self.normal,valid = trimesh.triangles.normals(self.tri)
        assert valid.all()
        self.color = colors.astype(float)
        # Restore some chroma to the painted steel after the GLB weathering pass.
        painted = np.isin(roles,['seat','court','drum','post','basket'])
        pigment = self.color[painted]
        self.color[painted] = (pigment+1.65*(pigment-pigment.mean(1,keepdims=True))).clip(26,244)
        self.glass = np.isin(roles,['lantern','clerestory','door','board'])
        self.sun = axes([-.87,.82,.53])
        lit = (self.normal@self.sun[:,2]>0) & ~self.glass[self.owner]
        t = self.tri[lit]@self.sun*35
        self.corner = t.min((0,1))-[5,5,0]
        t -= self.corner
        w,h = np.ceil(t.max((0,1))[:2]).astype(int)+6
        self.shadow,_ = projection.raster(t,w,h)

    def shade(self, depth, ids, source, basis, origin, scale, *, focal=None, sky=False):
        h,w = depth.shape
        hit = ids>=0
        y,x = np.nonzero(hit)
        z = depth[y,x]
        faces = source[ids[y,x]]
        if focal:
            p = np.column_stack(((x-(w-1)/2)*z/focal,((h-1)/2-y)*z/focal,-z))
        else:
            p = np.column_stack((x-w/2,h/2-y,z))/scale
        world = p @ basis.T+origin
        sun = world @ self.sun*35-self.corner
        u,v = sun[:,:2].astype(int).T
        beam = np.zeros(len(z))
        for a,b in ((0,0),(1,0),(0,1),(1,1)):
            beam += .25*(sun[:,2]+2.1>=self.shadow[v+b,u+a])
        n = self.normal[faces]
        beam *= np.maximum(n@self.sun[:,2],0)
        part = self.owner[faces]
        light = (.52+.15*n[:,1,None])*[.84,1,1.12]
        light += beam[:,None]*[.85,.71,.52]
        # Warm floor bounce in the hall; directed light picking out just
        # the bevels prevents the radial net dissolving into a grey wash.
        radius = np.hypot(world[:,0],world[:,2])
        hall = (radius<29.9)&(world[:,1]<21)
        role = self.roles[part]
        down = np.clip(-n[:,1],0,1)
        bounce = (.36+.26*down+.32*(n@[-.81,-.16,.42]))*hall
        light += bounce[:,None]*[1.17,.99,.79]
        # The lining of the recess is darker than the projecting flange.
        light[(role=='pan') & (down>0)] *= [.67,.74,.83]
        light[(role=='rib') & (down>0)] *= 1.29
        light[(role=='visor') & (down>0)] += .49
        light[role=='court'] *= [1.16,1.24,1.31]
        light[role=='paint'] = [1.24,1.24,1.19]
        light[role=='seat'] *= 1.27
        light[self.glass[part]] = [.69,1.12,1.29]
        if focal and np.hypot(*origin[::2])<29:
            light[self.glass[part]] = [2.22,1.78,1.67]
        light[self.roles[part]=='lantern'] = [1.48,1.25,1.14]
        # Recesses and silhouette edges measured in screen space.
        m = np.full_like(ids,-1)
        m[hit] = part
        d = np.where(hit,-depth if focal else depth/scale,-1e3)
        ink = np.ones_like(d)
        for axis in (0,1):
            ink -= .18*(m!=np.roll(m,1,axis))
            for k in (-11,-3,3,11):
                ink -= .061*np.clip((np.roll(d,k,axis)-d)*4,0,1)
        bg = np.linspace([34,105,146] if sky else PAPER,PAPER,h)
        rgb = np.broadcast_to(bg[:,None],(h,w,3)).astype(np.uint8)
        tone = ink[y,x]
        tone[role=='paint'] = 1
        rgb[y,x] = (self.color[part]*light*tone[:,None]).clip(0,255)
        return Image.fromarray(rgb)

    def camera(self, eye, target, angle, size=PANEL):
        w,h = size
        eye = np.array(eye)
        basis = axes(eye-target)
        keep = np.einsum('ij,ij->i',self.normal,eye-self.tri[:,0])>1e-7
        source = np.flatnonzero(keep)
        depth,ids = projection.perspective(self.tri[source],eye,target,w,h,hfov=angle,near=.12)
        return self.shade(depth,ids,source,basis,eye,1,focal=w/2/np.tan(np.deg2rad(angle/2)),sky=True)

    def ortho(self, out, centre, span, size, *, sky=False, below=None, above=None, cut=None):
        basis = axes(out)
        w,h = size
        scale = w/span
        source = np.flatnonzero(self.normal@basis[:,2]>1e-7)
        tri = self.tri[source]
        for axis,at,sign in ((1,below,-1),(1,above,1),(2,cut,-1)):
            if at is None:
                continue
            if axis != 2:
                tri[:,:,[axis,2]] = tri[:,:,[2,axis]]
            tri[:,:,2] = sign*(tri[:,:,2]-at)
            tri,sub = projection._clip_near(tri,0)
            source = source[sub]
            tri[:,:,2] = sign*tri[:,:,2]+at
            if axis != 2:
                tri[:,:,[axis,2]] = tri[:,:,[2,axis]]
        screen = (tri-centre)@basis*[scale,-scale,scale]+[w/2,h/2,0]
        depth,ids = projection.raster(screen,w,h)
        image = self.shade(depth,ids,source,basis,centre,scale,sky=sky)
        if cut is not None:
            # Poché the actual plane intersections, member by member. Stop if
            # a casting is open rather than silently closing its cut in 2D.
            draw = ImageDraw.Draw(image)
            at = self.raw[:,:,2]
            crossing = (at.min(1)<cut)&(at.max(1)>cut)
            palette = {'arm':'#dd5027','stem':'#dd5027','tie':'#dd5027','ring':'#dd5027',
                       'pan':'#963f2b','rib':'#dd5027','tier':'#084852','stair':'#084852'}
            for i in np.unique(self.members[crossing]):
                a,b = self.members.searchsorted([i,i+1])
                t = self.raw[a:b].reshape(-1,3)
                mesh = trimesh.Trimesh(t,np.arange(len(t)).reshape(-1,3),process=False)
                for loop in _contours(mesh,2,cut,0,1):
                    xy = (np.array(loop)-centre[:2])@basis[:2,:2]*[scale,-scale]+[w/2,h/2]
                    draw.polygon(tuple(xy.ravel()),fill=palette.get(self.roles[i],BLUE))
        return image

    def section(self):
        return self.ortho([0,.155,1],[0,10,.143],84,WIDE,cut=.143)

    def sightlines(self):
        """Plan at the rear of the bowl. Mark the actual blocked seats, not sectors."""
        size = 1620
        span = 63
        image = self.ortho([0,1,0],[0,0,0],span,(size,size),below=7.15)
        seats = eyes(self.raw,self.members,self.roles)
        blocked = obscured(self.raw,seats)
        draw = ImageDraw.Draw(image)
        for x,_,z in seats[blocked]:
            u,v = (np.array([x,z])/span+.5)*size
            draw.ellipse((u-5,v-5,u+5,v+5),fill=GOLD,outline=BLUE,width=2)
        return image


def main():
    expected = None if '--reload' in sys.argv else export()
    tri,owners,roles,colors,report = reload_mesh(expected)
    p = Studio(tri,owners,roles,colors)
    views = [
        ('exterior','FLAMINIO    /    THE FOLDED EAVE AND THE INCLINED TRESTLES',
         lambda: p.ortho([.18,.144,1],[0,8.64,0],85,WIDE,sky=True)),
        ('forks','PAIRED BEARINGS    /    THE PLAZA',
         lambda: p.camera([17.5,2.09,40.5],[-1,6.43,27.9],83)),
        ('interior','FROM THE RAKE    /    15 ROWS',
         lambda: p.camera([5.34,6.35,24.35],[-3,7.4,-2.2],101)),
        ('soffit','THE DIAMOND NET    /    TWO ORDERS AT THE LANTERN',
         lambda: p.ortho([0,-1,0],[0,0,0],66,(1620,1620),above=9.94)),
        ('plan','CENTRE MARK    /    GOLD = BLOCKED WITH OPAQUE BOARDS',p.sightlines),
        ('lantern','FROM THE COURT    /    36 FINS',
         lambda: p.camera([0,3.4,16.9],[0,19,-2],80)),
        ('cutaway','OPEN HALF    /    THE HOLLOW RAKE',
         lambda: p.ortho([-.34,.48,1],[0,12.8,.143],82,PANEL,cut=.143)),
        ('section','SECTION    /    THE RING AT THE EAVE AND THE CONTINUOUS TIE UNDER THE FEET',p.section),
    ]
    sheet = Image.new('RGB',(2160,4696),BLUE)
    draw = ImageDraw.Draw(sheet)
    draw.text((32,20),'ROMA    /    PALAZZETTO DELLO SPORT',font_size=49,fill=PAPER)
    draw.text((2126,31),'NERVI  +  VITELLOZZI     /     60 M     1,620 PANS     36 FORKS',
              font_size=25,fill=GOLD,anchor='ra')
    report['plates'] = {}
    y = 96
    for i,(name,label,render) in enumerate(views):
        im = render()
        path = OUT / f'{STEM}-{name}.png'
        im.save(path)
        with Image.open(path) as saved:
            saved.verify()
        report['plates'][name] = im.size
        print(path,flush=True)
        if name=='section':
            assert np.all(np.asarray(im)==[221,80,39],axis=2).sum()>6000
        x = 0
        if im.size != WIDE:
            im = im.resize((1080,1080 if im.width==im.height else 720),Image.Resampling.LANCZOS)
            x = 1080*((i-1)%2)
        sheet.paste(im,(x,y))
        draw.text((x+25,y+im.height+14),f'0{i+1}     {label}',font_size=22,fill=PAPER)
        if x or im.size==WIDE:
            y += im.height+56
    sheet.save(OUT / f'{STEM}.png')
    sheet.resize((900,1957),Image.Resampling.LANCZOS).save(OUT / f'{STEM}-preview.png')
    (OUT / f'{STEM}-reload.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()
