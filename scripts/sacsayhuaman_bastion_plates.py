"""OPENBLAS_NUM_THREADS=1 QT_QPA_PLATFORM=offscreen python -m scripts.sacsayhuaman_bastion_plates [--reload]"""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from core.architecture import projection, sacsayhuaman_bastion as sa
from core.architecture.io import export_mesh_artifact
from core.architecture.section import _contours

OUT = Path('build/apprenticeship/stone-monuments-showcase')
STEM = 'sacsayhuaman_bastion'
GLB = OUT/f'{STEM}.glb'


def export():
    OUT.mkdir(parents=True,exist_ok=True)
    model = sa.build()
    assert model.quality.status=='pass', [str(c)[:500] for c in model.quality.checks if c.status!='pass']
    nodes = {p.id for p in model.document.placements}
    print('Compiling',len(nodes),'members',flush=True)
    export_mesh_artifact(model.scene,GLB)
    return nodes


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


def measure(t,o,r):
    report = {'members':len(r),'triangles':len(t),'roles':dict(sorted(Counter(r).items())),
              'frontage_m':round(float(np.ptp(t[:,:,0])),4), 'curtains':sa.survey(t,o,r),
              'gallery':sa.seats(t,o,r)}
    fit = report['curtains']
    assert fit['open_faces']==fit['unreached']==0 and max(map(abs,fit['lost_elevation_m2']))<.001
    rows = sa.salients(t,o,r)
    report['teeth_per_wall'] = [len(row) for row in rows]
    assert report['teeth_per_wall']==[22,22,22]
    tips = np.array([[p['tip_z'] for p in row] for row in rows])
    assert np.allclose(-np.diff(tips,axis=0),[[9.144],[7.3152]],rtol=0,atol=sa.EPS)
    report['tip_offsets_m'] = np.round(-np.diff(tips,axis=0).mean(1),4).tolist()
    marks = report['markham'] = {}
    for n,hw in sa.SPECIAL.items():
        p = rows[0][n-1]
        assert np.allclose([p['height'],p['breadth']],hw,rtol=0,atol=sa.EPS)
        marks[str(n)] = {k:round(v,4) for k,v in p.items() if k!='member'}
    assert abs(marks['9']['angle']-85)<.001 and abs(marks['11']['angle']-90)<.001
    k = rows[0][8]['member']
    keep = o!=k
    lost = report['ninth_removed'] = sa.survey(t[keep],o[keep],r)
    assert lost['exposed_neighbours']==9 and lost['unreached']==1
    slipped = t.copy()
    slipped[~keep,:,2] -= .002
    slip = report['ninth_slid_2mm'] = sa.survey(slipped,o,r)
    assert slip['open_faces']==40
    section = sa.Section(t)
    for name,path in (('ascent',sa.ascent),('underground',sa.crossing)):
        count = 0
        for offset in (-.36,0,.36):
            stations = list(path(offset))
            assert not list(section.faults(stations)), (name,offset)
            count += len(stations)
        dy = abs(np.diff(np.array(stations)[:,1]))
        report[name] = {'bearing_and_2m_clearance_samples':count,'risers':int((dy>.01).sum()),
                        'max_rise_m':round(float(dy.max()),6)}
    return report,k


PAPER,INK,OCHRE = (251,238,205),(19,40,49),(250,174,72)
WIDE,SMALL,STRIP = (2400,1030),(1440,960),(2400,555)


def axes(out):
    n = trimesh.unitize(out)
    u = trimesh.unitize(np.cross([0,1,0],n))
    return np.column_stack((u,np.cross(n,u),n))


class Studio:
    """CPU pinhole and survey cameras. Compute the sun map in world space;
    keep the paired webs against IX for the second, damaged exposure."""
    def __init__(self,t,o,r,c,ninth):
        self.raw,self.members,self.roles,self.ninth = t,o,r,ninth
        self.paint = c.astype(float)
        xyz = np.ascontiguousarray(t,'f')
        xyz[abs(xyz)<1.e-12] = 0
        key = np.sort(xyz.view('V12').reshape(-1,3),axis=1).view('V36').ravel()
        _,inverse,count = np.unique(key,return_inverse=True,return_counts=True)
        keep = (count[inverse]==1)|np.isin(inverse,inverse[o==ninth])
        self.tri,self.ids = t[keep],o[keep]
        self.wound = (count[inverse[keep]]>1)&(self.ids!=ninth)
        self.normal,valid = trimesh.triangles.normals(self.tri)
        assert valid.all()
        self.sun = axes([-.76,1.,.95])
        self.density = 17
        lit = self.tri[self.normal@self.sun[:,2]>0]@self.sun*self.density
        self.origin = lit.min((0,1))-[5,5,0]
        lit -= self.origin
        w,h = np.ceil(lit.max((0,1))[:2]).astype(int)+6
        self.map,_ = projection.raster(lit,w,h)
        print('Sun',w,h,flush=True)

    def shade(self,depth,ids,source,basis,eye,scale,focal=0,damage=False):
        h,w = depth.shape
        y,x = np.nonzero(ids>=0)
        z = depth[y,x]
        faces = source[ids[y,x]]
        if focal:
            rays = np.column_stack(((x-(w-1)*.5)*z/focal,((h-1)*.5-y)*z/focal,-z))
        else:
            rays = np.column_stack((x-w/2,h/2-y,z))/scale
        p = rays@basis.T+eye
        n = self.normal[faces]
        sun = p@self.sun*self.density-self.origin
        u,v = sun[:,:2].astype(int).T
        direct = np.zeros(len(x))
        for i in (0,1):
            for j in (0,1):
                direct += .25*(self.map[v+i,u+j]<=sun[:,2]+1.85)
        direct *= np.maximum(n@self.sun[:,2],0.)
        ambient = .53+.155*n[:,1]+.08*(n@[.8,0,.5])
        light = ambient[:,None]*[.81,1.05,1.54]+direct[:,None]*[1.21,1.,.68]
        part = self.ids[faces]
        role = self.roles[part]
        # Light through the two shafts plus a warm lamp low in the tunnel.
        tunnel = (abs(p[:,2]-sa.GALLERY)<1.56)&(p[:,1]<sa.SUMMIT)&(p[:,1]>=sa.BASE[2]-.01)
        well = np.exp(-abs(abs(p[:,0]-sa.W)-36)*.42)
        lamp = 1./(1.+.085*(p[:,0]-sa.W+39.5)**2)
        lamp *= .88+.34*n[:,1]-.33*n[:,0]
        light[tunnel] = (.13+well[tunnel,None])*[.66,1.09,1.52]+lamp[tunnel,None]*[1.28,.78,.41]
        land = np.isin(role,('hill','plain','bench'))
        # Mineral return at the cut in the hill, grass only on the upper faces.
        rock = land&(n[:,1]<.5)
        light[rock] *= [.97,.73,1.14]
        light[np.isin(role,('jamb','lintel','head','basin'))] *= [1.19,1.08,.91]
        if damage:
            light[self.wound[faces]] = [1.54,.62,.35]
        # Joint ink, short-range contact shadow and subdued distance haze.
        m = np.full_like(ids,-1)
        m[y,x] = np.where(land,-2,part)
        d = np.where(ids>=0,-depth if focal else depth/scale,-1.e4)
        tone = np.ones_like(depth)
        for axis in (0,1):
            for k in (-1,1):
                tone -= .144*(m!=np.roll(m,k,axis))
                for j in (2,7,19):
                    tone -= .047*np.clip((np.roll(d,k*j,axis)-d)*3.,0,1)
        grain = np.random.default_rng(22).normal(0,.019,len(z))
        albedo = self.paint[part]*(tone[y,x]+grain)[:,None]*light
        # Roll off bright limestone without flattening the carved bevels.
        bright = albedo>207
        albedo[bright] = 255-48*np.exp((207-albedo[bright])/48)
        if focal:
            fog = (1-np.exp(-np.maximum(z-32,0)*.003))[:,None]
            albedo = (1-fog)*albedo+fog*[165,195,209]
        sky = np.linspace([32,105,142] if focal else PAPER,PAPER,h)
        rgb = np.broadcast_to(sky[:,None],(h,w,3)).astype('uint8')
        rgb[y,x] = albedo.clip(0,255)
        return Image.fromarray(rgb)

    def shot(self,eye,centre,angle,size=SMALL,damage=False):
        w,h = size
        eye = np.array(eye)
        forward = np.einsum('ij,ij->i',self.normal,eye-self.tri[:,0])>1.e-7
        source = np.flatnonzero(forward&((self.ids!=self.ninth) if damage else ~self.wound))
        depth,ids = projection.perspective(self.tri[source],eye,centre,w,h,hfov=angle,near=.13)
        focal = .5*w/np.tan(np.deg2rad(angle/2))
        return self.shade(depth,ids,source,axes(eye-centre),eye,1,focal,damage)

    def drawing(self,out,centre,span,size,cut=None):
        w,h = size
        centre = np.asarray(centre)
        basis = axes(out)
        scale = w/span
        source = np.flatnonzero((self.normal@basis[:,2]>1.e-7)&~self.wound)
        t = self.tri[source]-centre
        if cut is not None:
            # Clip at x or z before projecting. In the underlay, show only a
            # shallow strip behind the section, not the far side of the ridge.
            t[:,:,[cut,2]] = t[:,:,[2,cut]]
            t[:,:,2] *= -1
            t,idx = projection._clip_near(t,0.)
            t[:,:,2] *= -1
            t[:,:,[cut,2]] = t[:,:,[2,cut]]
            mask = t[:,:,cut].max(1)>-8
            source,t = source[idx[mask]],t[mask]
        screen = t@basis*[scale,-scale,scale]+[w/2,h/2,0]
        depth,ids = projection.raster(screen,w,h)
        im = self.shade(depth,ids,source,basis,centre,scale)
        if cut is None:
            return im
        draw = ImageDraw.Draw(im)
        axis = 2-cut
        at = centre[cut]
        coord = self.raw[:,:,cut]
        cross = (coord.min(1)<at)&(coord.max(1)>at)
        palette = {'plain':'#30414a','hill':'#414852','bench':'#575458','gallery':'#94462e',
                   'stair':'#ffc35f','bridge':'#f59231','corbel':'#f5c972','drum':'#ce6336',
                   'basin':'#4cabab','square':'#a54a34','head':'#ffc76b','lintel':'#ffb750'}
        for i in np.unique(self.members[cross]):
            a,b = self.members.searchsorted([i,i+1])
            pts = self.raw[a:b].reshape(-1,3)
            mesh = trimesh.Trimesh(pts,np.arange(len(pts)).reshape(-1,3),process=False)
            for path in _contours(mesh,cut,at,axis,1):
                xy = (np.array(path)-centre[[axis,1]])@basis[[axis,1],:2]*[scale,-scale]+[w/2,h/2]
                draw.polygon(tuple(xy.ravel()),fill=palette.get(self.roles[i],'#c47040'),outline=INK)
        return im


def pictures(p):
    x,y,z = sa.W,sa.BASE[2],sa.GALLERY
    return [
        ('exterior','THE PLAZA FRONT    /    THREE LINES OF DEFENCE AND THE SUMMIT COURTS',
         lambda: p.drawing([.29,.59,1],[sa.W,10.2,-16],184,WIDE)),
        ('plan','400 YARDS    /    22 SALIENTS PER WALL    /    TOWER COURTS ABOVE THE TRANSVERSE GALLERY',
         lambda: p.drawing([0,1,.41],[0,10,-17],379,STRIP)),
        ('ninth','IX    /    THE 85 DEGREE TURN    /    5.029 M',
         lambda: p.shot([-39.1,2.38,16.4],[-41.56,3.52,8.7],69)),
        ('loss','IX REMOVED    /    NINE EXPOSED NEIGHBOURS IN RUST',
         lambda: p.shot([-39.1,2.38,16.4],[-41.56,3.52,8.7],69,damage=True)),
        ('gate','TTIU    /    STAIR BEDS SCRIBED INTO THE REVEALS',
         lambda: p.shot([x+1.14,2.21,10.2],[x,3.4,1.8],80)),
        ('traverse','UPPER TRAVERSE    /    TOWARD UIRA-CCOCHA',
         lambda: p.shot([7.44,y+1.63,-7.52],[x,y+2.3,-14.5],86)),
        ('court','MUYUQ MARKA    /    THREE DRUMS, SPOKES AND BASIN',
         lambda: p.shot([x-6,43,-24],[x,18,-38],57)),
        ('interior','BELOW THE SUMMIT    /    CORBELS AND FIRST SHAFT',
         lambda: p.shot([x-42,y+1.33,z-.46],[x-35,y+1.53,z+.21],92)),
        ('section','CUT THROUGH TTIU AND UIRA-CCOCHA    /    ACAHUANA OFF SECTION    /    ROUND COURT AND GALLERY',
         lambda: p.drawing([1,.086,0],[x+.074,11,-22],63,WIDE,0)),
        ('gallery','COURT TO COURT    /    24 RISERS DOWN    /    TWO LIGHT WELLS    /    108 BRIDGING SLABS    /    24 RISERS UP',
         lambda: p.drawing([0,.05,1],[x,11,z+.134],151,STRIP,2)),
    ]


def main():
    nodes = None if '--reload' in sys.argv else export()
    scene = reload_mesh(nodes)
    report,k = measure(*scene[:3])
    print(report['curtains'],flush=True)
    studio = Studio(*scene,k)
    report['plates'] = {}
    sheet = Image.new('RGB',(2400,6120),INK)
    draw = ImageDraw.Draw(sheet)
    draw.text((30,14),'SAQSAYWAMAN    /    THE FOLDED WALL',font_size=58,fill=PAPER)
    draw.text((2368,33),'CUSCO    /    INKA    /    RESTORATION HYPOTHESIS',anchor='ra',font_size=28,fill=OCHRE)
    y = 100
    for i,(name,legend,render) in enumerate(pictures(studio),1):
        im = render()
        path = OUT/f'{STEM}-{name}.png'
        im.save(path)
        with Image.open(path) as saved:
            saved.verify()
        data = np.asarray(im)
        assert data.std()>17 and len(np.unique(data[:,:,0]))>45
        print(name,im.size,round(float(data.std()),2),flush=True)
        report['plates'][name] = im.size
        if im.size==SMALL:
            im = im.resize((1200,800),Image.Resampling.LANCZOS)
        x = 1200 if im.width==1200 and not i%2 else 0
        sheet.paste(im,(x,y))
        draw.text((x+24,y+im.height+16),f'{i:02d}    {legend}',fill=PAPER,font_size=23)
        if x or im.width==2400:
            y += im.height+60
    sheet = sheet.crop((0,0,2400,y))
    sheet.save(OUT/f'{STEM}.png')
    sheet.resize((960,round(y*.4)),Image.Resampling.LANCZOS).save(OUT/f'{STEM}-preview.png')
    (OUT/f'{STEM}-reload.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()
