"""Export GLB & reloaded-GLB 4-panel architectural plate sheet for Maramures Surdesti Church.

Run: python -m scripts.neon_timber_maramures_surdesti_plates [--reload]
"""
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from core.architecture import neon_timber_maramures_surdesti as surdesti
from .castle_plates import view

OUT = Path('build/neon-showcase/world-timber')

COLORS = dict(
    meadow='5f734e',
    stone='8c877d',
    logA='94653d',
    logADark='7d5331',
    logB='a37246',
    logBDark='875b36',
    trim='b58453',
    mast='734a2b',
    board='bd8e5c',
    glass='4b6e87',
    peg='ebb946',
    shingle='524b45',
    shingleDark='3f3a36',
    ridge='302c29',
    iron='2c3138',
    gold='f0c03e',
    wine='8c2929',
    blue='284e82',
)


def export(path, builder):
    scene = trimesh.Scene()
    materials, instances = {}, {}
    for i, (role, mesh) in enumerate(builder()):
        color = COLORS.get(role, '8f653e')
        if role in ('shingle', 'shingleDark', 'logA', 'logB'):
            shift = (i * 11 % 11) - 5
            color = bytes(max(0, min(255, c + shift)) for c in bytes.fromhex(color)).hex()
        if color not in materials:
            materials[color] = trimesh.visual.material.PBRMaterial(
                baseColorFactor=list(bytes.fromhex(color + 'ff')),
                metallicFactor=0.25 if role in ('gold', 'iron') else 0.0,
                roughnessFactor=0.55 if role in ('gold', 'iron') else 0.86,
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


def _exploded_dovetail_triangles():
    """Export and reload exploded Carpathian interlocking half-dovetail oak corner (cheotori)."""
    jpath = OUT / 'maramures_surdesti_joinery.glb'

    def _joint_builder():
        offsets = {
            'logA': 0.0,
            'logB': 0.30,
            'logADark': 0.72,
            'logBDark': 1.02,
            'peg': 0.36,
        }
        for role, m in surdesti.carpathian_dovetail_joint():
            yield role, m.copy().apply_translation([0.0, offsets[role], 0.0])

    export(jpath, _joint_builder)
    tri, rgb, _ = reload_glb(jpath)
    return tri, rgb


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    name = 'maramures_surdesti'
    path = OUT / f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path, surdesti.members)
    tri, rgb, roles = reload_glb(path)
    j_tri, j_rgb = _exploded_dovetail_triangles()

    views = [
        ('exterior', [-0.74, 0.22, -1.0], [0.0, 25.5, -1.2], 58.0, None),
        ('interior', [-0.52, 0.28, -1.0], [0.0, 4.8, 0.5], 13.8, (2, -5.5)),
        ('section', [-1.0, 0.0, 0.0], [0.0, 26.2, -1.0], 57.0, (0, 0.0)),
        ('joinery', [0.76, 0.44, 0.82], [0.55, 0.85, 0.55], 3.4, None),
    ]

    def filters(i):
        if i == 1:
            # Cutaway revealing oak-log nave, timber plank barrel vault (bolta), gilded iconostasis & bell-tower masts!
            cent = tri.mean(1)
            return (
                (cent[:, 1] < 10.5)
                & (cent[:, 2] > -7.2)
                & ~np.isin(roles, ['shingle', 'shingleDark', 'ridge', 'meadow', 'iron'])
            )
        return np.ones(len(tri), bool)

    render_sheet(name, tri, rgb, views, filters, extra_panels={3: (j_tri, j_rgb)})


if __name__ == '__main__':
    main()
