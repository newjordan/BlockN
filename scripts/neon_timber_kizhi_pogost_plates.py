"""Export GLB & reloaded-GLB 4-panel architectural plate sheet for Kizhi Transfiguration Cathedral.

Run: python -m scripts.neon_timber_kizhi_pogost_plates [--reload]
"""
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from core.architecture import neon_timber_kizhi_pogost as kizhi
from .castle_plates import view

OUT = Path('build/neon-showcase/world-timber')

COLORS = dict(
    lake='4c6c84',
    islet='687854',
    stone='848078',
    silllog='b78652',
    silllogDark='9d6e3f',
    caplog='c79760',
    caplogDark='aa7b49',
    locklog='d3a56d',
    nagel='f2b84b',
    shake='6e675e',
    bark='57514a',
    verge='8c5f3a',
    corbel='8d5c34',
    trim='d9b17a',
    drum='8f7559',
    silver='bcc2c9',
    aspen='9fa8b2',
    pearl='d4d9df',
    spire='e5b94c',
    gold='f0c34a',
    board='c29563',
    tread='cfa16d',
    mast='99673c',
    girder='855630',
    frame='6e3d24',
    blue='284e82',
    ochre='cf8e34',
    wine='8c2d2d',
)


def export(path, builder):
    scene = trimesh.Scene()
    materials, instances = {}, {}
    for i, (role, mesh) in enumerate(builder()):
        color = COLORS.get(role, '8f653e')
        if role in ('silver', 'aspen', 'pearl', 'shake', 'bark'):
            shift = (i * 11 % 11) - 5
            color = bytes(max(0, min(255, c + shift)) for c in bytes.fromhex(color)).hex()
        if color not in materials:
            materials[color] = trimesh.visual.material.PBRMaterial(
                baseColorFactor=list(bytes.fromhex(color + 'ff')),
                metallicFactor=0.08 if role in ('gold', 'spire', 'silver', 'pearl') else 0.0,
                roughnessFactor=0.72 if role in ('silver', 'aspen', 'pearl') else 0.85,
            )
        mesh.visual = trimesh.visual.TextureVisuals(material=materials[color])
        name = f'{path.stem}.{role}.{i}'
        origin = mesh.vertices[0].copy()
        mesh.apply_translation(-origin)
        signature = (color, mesh.vertices.round(6).tobytes(), mesh.faces.tobytes())
        transform = trimesh.transformations.translation_matrix(origin)
        if signature in instances:
            scene.graph.update(frame_to=name, matrix=transform, geometry=instances[signature])
        else:
            instances[signature] = name
            scene.add_geometry(mesh, node_name=name, geom_name=name, transform=transform)
    scene.export(path)


def reload_glb(path):
    scene = trimesh.load_scene(path, process=False)
    triangles, colors, roles = [], [], []
    verified = set()
    for node in scene.graph.nodes_geometry:
        matrix, key = scene.graph[node]
        m = scene.geometry[key]
        if key not in verified:
            assert m.is_volume, f'Non-volume mesh: {node}'
            verified.add(key)
        triangles.append(trimesh.transform_points(m.vertices, matrix)[m.faces])
        colors.extend([m.visual.material.main_color[:3]] * len(m.faces))
        roles.extend([node.split('.')[1]] * len(m.faces))
    tri = np.concatenate(triangles)
    normals = trimesh.triangles.normals(tri)[0]
    shade = 0.56 + 0.50 * np.maximum(0.0, normals @ [-0.52, 0.72, -0.46])
    rgb = np.array(colors) * shade[:, None]
    print(f'{path.stem}: {len(triangles)} solid members; {len(tri)} triangles')
    return tri, rgb, np.array(roles)


def render_sheet(name, tri, rgb, views, filter_fn, extra_panels=None):
    sheet = Image.new('RGB', (1200, 1260), '#1f2630')
    for i, (label, eye, center, span, cut) in enumerate(views):
        if extra_panels and i in extra_panels:
            t_sub, c_sub = extra_panels[i]
            image = view(t_sub, c_sub, eye, center, span, (1200, 1200), cut)
        else:
            keep = filter_fn(i)
            image = view(tri[keep], rgb[keep], eye, center, span, (1200, 1200), cut)
        image.save(OUT / f'{name}-{label}.png')
        x, y = (i % 2) * 600, (i // 2) * 630
        sheet.paste(image.resize((600, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text(
            (x + 16, y + 604),
            f'0{i + 1}  /  {name.upper()}  /  {label.upper()}',
            fill='#ebe6da',
            font_size=15,
        )
    out_png = OUT / f'{name}.png'
    sheet.save(out_png)
    print(f'Wrote {out_png}')


def _exploded_joinery_triangles():
    """Export and reload the dedicated exploded 3-course octagonal saddle-notch joint."""
    jpath = OUT / 'kizhi_pogost_joinery.glb'

    def _joint_builder():
        # Explode vertically so saddle notches & oak nagel dowels read unmistakably
        offsets = {
            'silllog': 0.0,
            'caplog': 0.42,
            'locklog': 0.92,
            'caplogDark': 1.34,
            'nagel': 0.48,
        }
        for role, m in kizhi.joinery_corner_assembly(apothem=7.6, base_y=0.0):
            yield role, m.copy().apply_translation([0.0, offsets.get(role, 0.0), 0.0])

    export(jpath, _joint_builder)
    tri, rgb, _ = reload_glb(jpath)
    return tri, rgb


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    name = 'kizhi_pogost'
    path = OUT / f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path, kizhi.members)
    tri, rgb, roles = reload_glb(path)
    j_tri, j_rgb = _exploded_joinery_triangles()

    # Corner coordinate for joinery panel: face 0 meets face 1 at (7.6*tan(pi/8), y, 7.6) = (3.148, y, 7.6)
    cx = 7.6 * kizhi.T
    views = [
        ('exterior', [-0.62, 0.34, -1.0], [0.0, 17.5, 0.0], 45.0, None),
        ('interior', [-0.52, 0.36, -1.0], [0.0, 5.5, 1.0], 17.0, (2, -4.0)),
        ('section', [-1.0, 0.0, 0.0], [0.0, 18.2, 0.6], 43.0, (0, 0.0)),
        ('joinery', [0.72, 0.46, 0.85], [cx, 0.96, 7.6], 3.4, None),
    ]

    def filters(i):
        if i == 1:
            # Cutaway interior looking cleanly into main octagonal nave, iconostasis & nebo ceiling
            cent = tri.mean(1)
            r_xz = np.hypot(cent[:, 0], cent[:, 2])
            return (
                (cent[:, 1] < 13.6)
                & (cent[:, 2] > -6.8)
                & (r_xz < 8.15)
                & ~np.isin(roles, ['lake', 'islet', 'shake', 'bark', 'verge', 'silver', 'aspen', 'pearl', 'drum', 'spire'])
            )
        return np.ones(len(tri), bool)

    render_sheet(name, tri, rgb, views, filters, extra_panels={3: (j_tri, j_rgb)})


if __name__ == '__main__':
    main()
