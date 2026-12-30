"""OPENBLAS_NUM_THREADS=1 python -m scripts.zhaozhou_arch_plates [--reload]"""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from core.architecture import projection
from core.architecture.io import export_mesh_artifact
from core.architecture.section import _contours
from core.architecture.stone_routes import blocked
from core.architecture.zhaozhou_arch import (
    SPRING, STONES, aperture_areas, build, deck, fan_faults, route, waterways,
)

OUT = Path("build/apprenticeship/stone-monuments-showcase")
STEM = "zhaozhou_arch"
GLB = OUT / f"{STEM}.glb"


def export():
    OUT.mkdir(parents=True, exist_ok=True)
    model = build()
    assert model.quality.status == "pass", [c for c in model.quality.checks if c.status != "pass"]
    export_mesh_artifact(model.scene, GLB)
    return {p.id for p in model.document.placements}


def reload_mesh(expected):
    scene = trimesh.load_scene(GLB, process=False)
    nodes = scene.graph.nodes_geometry
    if expected is not None:
        assert set(nodes) == expected
    triangles, owners, colors, roles = [], [], [], []
    for i, name in enumerate(nodes):
        m, k = scene.graph[name]
        mesh = scene.geometry[k]
        triangles.append(trimesh.transform_points(mesh.vertices, m)[mesh.faces])
        owners.extend([i]*len(mesh.faces))
        colors.append(mesh.metadata["color"])
        roles.append(name.split(".")[1])
    tri = np.concatenate(triangles)
    samples = list(route())
    faults = list(blocked(tri, samples))
    assert not faults, faults[:3]
    report = {"members": len(nodes), "triangles": len(tri), "roles": Counter(roles),
              "deck_samples": len(samples), "blocked": len(faults)}
    owners, roles = np.asarray(owners), np.asarray(roles)
    faults = list(fan_faults(tri[np.isin(roles, ["rib", "key"])[owners]]))
    assert not faults, faults[:1]
    areas = aperture_areas(tri)
    assert np.allclose(areas, [18.7011, 7.53575, 186.97477, 7.53575, 18.7011], atol=.0001)
    levels = np.array([.25, 1.83, 4.07, 5.79, 6.50])
    widths = [np.round(g[:, 1]-g[:, 0], 5).tolist() for g in waterways(tri, SPRING+levels)]
    assert list(map(len, widths)) == [1, 3, 5, 5, 3]
    report.update(rib_traverses=6*STONES, fan_faults=len(faults),
                  projected_open_m2_above_spring=areas.round(5).tolist(),
                  four_eyes_m2=round(float(areas.sum()-areas[2]), 5),
                  clear_widths_m_by_level_over_spring_m=dict(zip(map(str, levels), widths)))
    print(report, flush=True)
    return tri, owners, np.asarray(colors), roles, report


PAPER = (246, 239, 216)
INK = (20, 43, 50)
JADE = (123, 200, 188)
WIDE, DETAIL = (2160, 864), (1620, 1080)


def axes(direction):
    out = trimesh.unitize(direction)
    right = trimesh.unitize(np.cross([0, 1, 0], out))
    return np.column_stack([right, np.cross(out, right), out])


class Plates:
    def __init__(self, tri, owners, colors, roles):
        self.all, self.members = tri, owners
        self.colors, self.roles = colors, roles
        # Suppress exactly paired internal triangles only after all audits.
        points = np.ascontiguousarray(tri, dtype=np.float32).view('V12').reshape(-1, 3)
        _, ids, count = np.unique(np.sort(points, axis=1).view('V36'), return_index=True,
                                  return_counts=True)
        exterior = np.sort(ids[count == 1])
        self.tri, self.owners = tri[exterior], owners[exterior]
        self.normals, valid = trimesh.triangles.normals(self.tri)
        assert valid.all()
        self.sun = axes([-.63, .93, .68])
        lit = self.normals @ self.sun[:, 2] > 0
        points = self.tri[lit] @ self.sun * 40
        self.origin = points.min((0, 1))-[3, 3, 0]
        points -= self.origin
        w, h = np.ceil(points.max((0, 1))[:2]).astype(int)+4
        self.shadow, _ = projection.raster(points, w, h)

    def shade(self, depth, ids, faces, basis, origin, scale, focal=None, sky=False):
        h, w = ids.shape
        y, x = np.nonzero(ids >= 0)
        z = depth[y, x]
        hits = faces[ids[y, x]]
        if focal:
            local = np.column_stack([(x-(w-1)/2)*z/focal, ((h-1)/2-y)*z/focal, -z])
        else:
            local = np.column_stack([x-w/2, h/2-y, z])/scale
        world = local @ basis.T + origin
        sun = (world @ self.sun)*40-self.origin
        sx, sy = sun[:, :2].astype(int).T
        direct = np.zeros(len(x))
        for i, j in ((0,0),(1,0),(0,1),(1,1)):
            direct += .25*(sun[:, 2]+1.95 >= self.shadow[sy+j, sx+i])
        n = self.normals[hits]
        direct *= np.clip(n @ self.sun[:, 2], 0, .63)
        # Cool reflected light washes the underside of the barrel.
        bounce = np.maximum(-n[:, 1], 0)*(.6+.4*np.cos(world[:, 2]*.72))
        light = (.56+.09*n[:, 1, None])*[.93,1.,1.07] + bounce[:, None]*[.25,.32,.34]
        light += direct[:, None]*[1.10,.96,.75]
        members = np.where(ids >= 0, self.owners[faces[ids]], -1)
        d = np.where(ids >= 0, -depth if focal else depth/scale, -1000.)
        tone = np.ones_like(d)
        for axis in (0, 1):
            tone -= .26*(members != np.roll(members, 1, axis))
            for shift in (-12,-3,3,12):
                tone -= .061*np.clip((np.roll(d, shift, axis)-d)*3.5, 0, 1)
        background = np.linspace([60,132,161] if sky else PAPER, PAPER, h)
        rgb = np.broadcast_to(background[:, None], (h,w,3)).astype(np.uint8)
        rgb[y,x] = (self.colors[members[y,x]]*light*tone[y,x,None]).clip(0,255)
        return rgb

    def camera(self, eye, target, fov):
        w, h = DETAIL
        eye = np.asarray(eye)
        basis = axes(eye-target)
        front = np.einsum('ij,ij->i', self.normals, eye-self.tri[:, 0]) > 1e-6
        faces = np.flatnonzero(front)
        d, ids = projection.perspective(self.tri[faces], eye, target, w, h, hfov=fov, near=.09)
        focal = .5*w/np.tan(np.deg2rad(fov/2))
        return Image.fromarray(self.shade(d, ids, faces, basis, eye, 1, focal, True))

    def ortho(self, direction, center, span, size, sky=False):
        basis = axes(direction)
        w, h = size
        scale = w/span
        faces = np.flatnonzero(self.normals @ basis[:, 2] > 1e-7)
        points = (self.tri[faces]-center) @ basis * [scale,-scale,scale]+[w/2,h/2,0]
        d, ids = projection.raster(points, w, h)
        rgb = self.shade(d, ids, faces, basis, center, scale, sky=sky)
        return rgb, d

    def river(self):
        """Two solved orthographic views about an illustrative water datum."""
        w, h = WIDE
        datum, span = SPRING-.04, 55
        direction = np.array([.083,.075,1.])
        center = [0, datum+2.1, 0]
        rgb, depth = self.ortho(direction, center, span, WIDE, True)
        reflection, _ = self.ortho(direction*[1,-1,1], [0,datum-2.1,0], span, WIDE, True)
        y, x = np.indices((h, w))
        row = (h/2-y)*span/w
        up = axes(direction)[1]
        # Continue the sky to the far edge of the river beyond the arch.
        wet = (row*up[1]+depth*up[2]*span/w < -2.1) & (row < -2.1+up[2]*11)
        ripple = np.sin(.021*x+.95*y+np.sin(.008*x)) + np.cos(.006*x-1.64*y)
        offset = (.65+np.maximum(-row-2.1,0)*.68)*ripple
        water = reflection[(h-1-y+offset.astype(int)).clip(0,h-1), x]
        rgb[wet] = (.46*water[wet]+[14,54,59]+ripple[wet,None]*5).clip(0,255)
        return Image.fromarray(rgb)

    def section(self, center, span, size, cut=.073):
        """Clip the far half, then fill the true triangle/plane loops stone by stone."""
        w, h = size
        scale = w/span
        center = np.array([*center, cut])
        basis = axes([0,.135,1] if size == WIDE else [-.28,.34,1])
        t = self.tri.copy()
        t[:, :, 2] = cut-t[:, :, 2]
        part, source = projection._clip_near(t, 0)
        part[:, :, 2] = cut-part[:, :, 2]
        points = (part-center) @ basis * [scale,-scale,scale]+[w/2,h/2,0]
        _, ids = projection.raster(points, w, h)
        rgb = (.56*self.colors[self.owners[source[ids]]] + .44*np.array(PAPER)).astype(np.uint8)
        rgb[ids < 0] = PAPER
        image = Image.fromarray(rgb)
        draw = ImageDraw.Draw(image)
        palette = {'rib':'#305158', 'key':'#dc632f', 'backing':'#59928c', 'flood':'#b7472c',
                   'spandrel':'#ad8357', 'road':'#302f33', 'skewback':'#523b35', 'footing':'#685555'}
        for i in np.unique(self.members[(self.all[:,:,2].min(1) < cut) & (self.all[:,:,2].max(1) > cut)]):
            lo, hi = self.members.searchsorted([i,i+1])
            t = self.all[lo:hi]
            mesh = trimesh.Trimesh(t.reshape(-1,3), np.arange(len(t)*3).reshape(-1,3), process=False)
            for loop in _contours(mesh, 2, cut, 0, 1):
                p = (np.array(loop)-center[:2]) @ basis[:2, :2]*[scale,-scale]+[w/2,h/2]
                draw.polygon(tuple(p.ravel()), fill=palette[self.roles[i]], outline=PAPER, width=1)
        return image


def main():
    expected = None if '--reload' in sys.argv else export()
    tri, owners, colors, roles, report = reload_mesh(expected)
    plates = Plates(tri, owners, colors, roles)
    views = [
        ('exterior', 'XIAO RIVER     /     ONE SEGMENT, FOUR FLOOD EYES', plates.river),
        ('overlook', 'THREE LANES     /     A WAIST AT THE CROWN',
         lambda: Image.fromarray(plates.ortho([1.26,.72,1], [0,5.65,0], 46.2, DETAIL)[0])),
        ('deck', 'ON THE RAMP     /     CLOUDS AND PEARLS',
         lambda: plates.camera([-21.4,deck(21.4)+1.78,3.42], [-8,deck(8)-.1,1.18], 79)),
        ('interior', 'INSIDE THE OUTER EYE     /     SPRING TO SILL',
         lambda: plates.camera([20.35,4.27,3.58], [20.85,5.34,-2.1], 93)),
        ('soffit', 'FROM BELOW     /     STAGGERED IRON DOVETAILS',
         lambda: plates.camera([-4.6,5.8,-.61], [-1.8,9.35,.36], 88)),
        ('mask', 'WATER BEAST     /     THE CROWN JOINT',
         lambda: Image.fromarray(plates.ortho([.39,-.26,1], [0,10.30,4.25], 6.1, DETAIL)[0])),
        ('shoulder', 'CUTAWAY     /     RADIAL SEAT AND OPEN HAUNCH',
         lambda: plates.section([17.55,5.59], 17.95, DETAIL)),
        ('section', 'LONGITUDINAL SECTION     /     THE BACKING CARRIES THE FOUR SMALL BARRELS',
         lambda: plates.section([0,5.64], 54.3, WIDE)),
    ]
    sheet = Image.new('RGB', (2160, 4298), INK)
    draw = ImageDraw.Draw(sheet)
    draw.text((36,21), 'ANJI    /    ZHAOZHOU', font_size=54, fill=PAPER)
    draw.text((2118,31), 'SUI    +    HEBEI       /       37.37 M  SPAN      7.29 M  RISE      28  RIBS',
              font_size=27, fill=JADE, anchor='ra')
    report['plates'] = {}
    for i, (name, title, render) in enumerate(views):
        image = render()
        path = OUT / f'{STEM}-{name}.png'
        image.save(path)
        with Image.open(path) as saved:
            saved.verify()
        report['plates'][name] = image.size
        print(path, flush=True)
        if name in ('section', 'shoulder'):
            # Both arch families must actually be cut, not just drawn in elevation.
            for color in ((48,81,88), (183,71,44)):
                assert np.count_nonzero(np.all(np.asarray(image) == color, axis=2)) > 5000
        if image.size == DETAIL:
            image = image.resize((1080,720), Image.Resampling.LANCZOS)
        x = 1080*((i-1)%2) if i else 0
        y = 1024+780*((i-1)//2) if i else 100
        sheet.paste(image,(x,y))
        draw.text((x+30,y+image.height+16), f'0{i+1}     {title}', fill=PAPER, font_size=23)
    sheet.save(OUT / f'{STEM}.png')
    sheet.resize((864,1719), Image.Resampling.LANCZOS).save(OUT / f'{STEM}-preview.png')
    (OUT / f'{STEM}-reload.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
