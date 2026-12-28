"""Export GLB & reloaded-GLB 4-panel architectural plate sheet for Okinawa Shuri Castle Seiden Palace.

Run: python -m scripts.neon_timber_shuri_seiden_plates [--reload]
"""
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from core.architecture import neon_timber_shuri_seiden as shuri
from .castle_plates import view

OUT = Path('build/neon-showcase/world-timber')

COLORS = dict(
    ground='c9b69c',
    unaRed='b55b45',
    unaWhite='e8e2d5',
    limestone='cfc7b6',
    limestoneLight='e3dcd0',
    floor='694228',
    vermilion='ba2b1e',
    vermilionDark='8f1e14',
    column='b0271c',
    masu='9c2016',
    hijiki='c43123',
    koma='8f1e14',
    keta='a32318',
    taruki='8c2219',
    akagawara='b8492e',
    akagawaraDark='993922',
    gold='f0c03e',
)


def export(path, builder):
    scene = trimesh.Scene()
    materials, instances = {}, {}
    for i, (role, mesh) in enumerate(builder()):
        color = COLORS.get(role, 'ba2b1e')
        if role in ('akagawara', 'akagawaraDark', 'limestone', 'vermilion'):
            shift = (i * 11 % 11) - 5
            color = bytes(max(0, min(255, c + shift)) for c in bytes.fromhex(color)).hex()
        if color not in materials:
            materials[color] = trimesh.visual.material.PBRMaterial(
                baseColorFactor=list(bytes.fromhex(color + 'ff')),
                metallicFactor=0.60 if role == 'gold' else 0.0,
                roughnessFactor=0.30 if role == 'gold' else 0.78,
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


def _exploded_ryukyu_triangles():
    """Export and reload exploded Ryukyu vermilion column + masu + hijiki + koma + keta + typhoon taruki rafter."""
    jpath = OUT / 'shuri_seiden_joinery.glb'

    def _joint_builder():
        for role, m in shuri.ryukyu_vermilion_bracket_joint():
            mm = m.copy()
            if role == 'masu':
                mm.apply_translation([0.0, 0.34, 0.0])
            elif role == 'hijiki':
                mm.apply_translation([0.0, 0.68, 0.0])
            elif role == 'koma':
                mm.apply_translation([0.0, 1.00, 0.0])
            elif role == 'keta':
                mm.apply_translation([0.0, 1.38, 0.0])
            elif role == 'taruki':
                mm.apply_translation([0.0, 1.85, 0.16])
            yield role, mm

    export(jpath, _joint_builder)
    tri, rgb, _ = reload_glb(jpath)
    return tri, rgb


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    name = 'shuri_seiden'
    path = OUT / f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path, shuri.members)
    tri, rgb, roles = reload_glb(path)
    j_tri, j_rgb = _exploded_ryukyu_triangles()

    views = [
        ('exterior', [-0.56, 0.30, -1.0], [0.0, 8.8, -1.5], 40.0, None),
        ('interior', [-0.42, 0.32, -1.0], [0.0, 6.2, 1.2], 23.0, (2, -6.2)),
        ('section', [-1.0, 0.0, 0.0], [0.0, 9.6, -1.5], 32.0, (0, 0.0)),
        ('joinery', [0.64, 0.28, 0.84], [0.0, 2.75, 0.10], 6.0, None),
    ]

    def filters(i):
        if i == 1:
            # Cutaway straight into the crimson-and-gold Ryukyu Usasu Royal Throne Hall, gilded dragon
            # canopy baldachin, vermilion palace colonnade & upper imperial gallery!
            cent = tri.mean(1)
            return (
                (cent[:, 2] > -6.2)
                & (cent[:, 1] < 13.0)
                & ~np.isin(roles, ['akagawara', 'akagawaraDark', 'unaRed', 'unaWhite', 'ground'])
            )
        return np.ones(len(tri), bool)

    render_sheet(name, tri, rgb, views, filters, extra_panels={3: (j_tri, j_rgb)})


if __name__ == '__main__':
    main()
