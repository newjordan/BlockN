"""Export GLB & reloaded-GLB 4-panel architectural plate sheet for Khiva Juma Hypostyle Mosque & Minaret.

Run: python -m scripts.neon_timber_khiva_juma_plates [--reload]
"""
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from core.architecture import neon_timber_khiva_juma as khiva
from .castle_plates import view

OUT = Path('build/neon-showcase/world-timber')

COLORS = dict(
    ground='c7b494',
    brickFloor='b89e78',
    brick='cfa87c',
    brickDark='b08a61',
    roofEarth='bfa078',
    roofEarthDark='ab8d67',
    stone_base='dedad2',
    ustun='523522',
    muqarnas='6b452c',
    qosh='7d5235',
    girder='8c5f3f',
    rafter='a1704c',
    turquoise='289ca6',
    cobalt='224b8a',
    whiteTile='f0ece4',
    water='398fa8',
    gold='ebb834',
)


def export(path, builder):
    scene = trimesh.Scene()
    materials, instances = {}, {}
    for i, (role, mesh) in enumerate(builder()):
        color = COLORS.get(role, 'cfa87c')
        if role in ('brick', 'brickDark', 'roofEarth', 'roofEarthDark', 'ustun'):
            shift = (i * 11 % 11) - 5
            color = bytes(max(0, min(255, c + shift)) for c in bytes.fromhex(color)).hex()
        if color not in materials:
            materials[color] = trimesh.visual.material.PBRMaterial(
                baseColorFactor=list(bytes.fromhex(color + 'ff')),
                metallicFactor=0.45 if role == 'gold' else 0.0,
                roughnessFactor=0.32 if role in ('turquoise', 'cobalt', 'gold', 'water') else 0.84,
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


def _exploded_muqarnas_triangles():
    """Export and reload exploded Khiva marble base + carved elm ustun + muqarnas capital + qosh + beams."""
    jpath = OUT / 'khiva_juma_joinery.glb'

    def _joint_builder():
        for role, m in khiva.khiva_muqarnas_ustun_joint():
            mm = m.copy()
            if role == 'stone_base':
                mm.apply_translation([0.0, -0.28, 0.0])
            elif role == 'muqarnas':
                mm.apply_translation([0.0, 0.36, 0.0])
            elif role == 'qosh':
                mm.apply_translation([0.0, 0.72, 0.0])
            elif role == 'girder':
                mm.apply_translation([0.0, 1.12, 0.0])
            elif role == 'rafter':
                mm.apply_translation([0.0, 1.48, 0.0])
            yield role, mm

    export(jpath, _joint_builder)
    tri, rgb, _ = reload_glb(jpath)
    return tri, rgb


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    name = 'khiva_juma'
    path = OUT / f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path, khiva.members)
    tri, rgb, roles = reload_glb(path)
    j_tri, j_rgb = _exploded_muqarnas_triangles()

    views = [
        ('exterior', [-0.58, 0.34, -1.0], [1.2, 11.5, -1.5], 48.0, None),
        ('interior', [-0.42, 0.36, -1.0], [0.0, 3.0, 1.5], 25.0, (2, -9.8)),
        ('section', [0.0, 0.0, -1.0], [0.0, 3.4, 0.0], 33.0, (2, -1.5)),
        ('joinery', [0.64, 0.28, 0.84], [0.0, 2.25, 0.0], 6.0, None),
    ]

    def filters(i):
        if i == 1:
            # Cutaway straight into the hypnotic forest of carved elm ustun columns, marble bases,
            # winged qosh bolsters, twin turquoise hauz pools & Qibla Mihrab beneath the beamed cedar ceiling!
            cent = tri.mean(1)
            return (
                (cent[:, 2] > -9.6)
                & (cent[:, 1] < 5.38)
                & ~np.isin(roles, ['roofEarth', 'roofEarthDark', 'ground'])
            )
        return np.ones(len(tri), bool)

    render_sheet(name, tri, rgb, views, filters, extra_panels={3: (j_tri, j_rgb)})


if __name__ == '__main__':
    main()
