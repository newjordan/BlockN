"""Export GLB & reloaded-GLB 4-panel architectural plate sheet for Mandalay Shwenandaw Monastery.

Run: python -m scripts.neon_timber_shwenandaw_kyaung_plates [--reload]
"""
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from core.architecture import neon_timber_shwenandaw_kyaung as shwe
from .castle_plates import view

OUT = Path('build/neon-showcase/world-timber')

COLORS = dict(
    ground='b5a88e',
    brick='96543d',
    plaster='ede7da',
    teakStilt='523622',
    teakWall='452d1c',
    girderX='69462d',
    girderZ='785134',
    board='8c6240',
    boardAlt='7d5637',
    roofTeak='3d291c',
    roofDark='2e1f15',
    duyin='9e6b38',
    goldCol='c78d2e',
    crimson='9e2820',
    gold='f0c03e',
)


def export(path, builder):
    scene = trimesh.Scene()
    materials, instances = {}, {}
    for i, (role, mesh) in enumerate(builder()):
        color = COLORS.get(role, '6e482b')
        if role in ('roofTeak', 'roofDark', 'board', 'boardAlt'):
            shift = (i * 11 % 9) - 4
            color = bytes(max(0, min(255, c + shift)) for c in bytes.fromhex(color)).hex()
        if color not in materials:
            materials[color] = trimesh.visual.material.PBRMaterial(
                baseColorFactor=list(bytes.fromhex(color + 'ff')),
                metallicFactor=0.25 if role in ('gold', 'goldCol') else 0.0,
                roughnessFactor=0.45 if role in ('gold', 'goldCol') else 0.85,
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


def _exploded_teak_stilt_triangles():
    """Export and reload exploded Burmese teak stilt + orthogonal double girders + gilded column + duyin."""
    jpath = OUT / 'shwenandaw_kyaung_joinery.glb'

    def _joint_builder():
        g_idx = 0
        for role, m in shwe.burmese_teak_stilt_joint():
            mm = m.copy()
            if role == 'girderX':
                mm.apply_translation([0.65, 0.0, 0.0])
            elif role == 'girderZ':
                mm.apply_translation([0.0, 0.0, -0.65])
            elif role == 'goldCol':
                mm.apply_translation([0.0, 0.56, 0.0])
            elif role == 'duyin':
                mm.apply_translation([0.48, 0.56, 0.0])
            elif role == 'gold':
                if g_idx == 0:
                    mm.apply_translation([0.65, 0.28, 0.0])
                else:
                    mm.apply_translation([0.0, 0.28, -0.65])
                g_idx += 1
            yield role, mm

    export(jpath, _joint_builder)
    tri, rgb, _ = reload_glb(jpath)
    return tri, rgb


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    name = 'shwenandaw_kyaung'
    path = OUT / f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path, shwe.members)
    tri, rgb, roles = reload_glb(path)
    j_tri, j_rgb = _exploded_teak_stilt_triangles()

    views = [
        ('exterior', [-0.62, 0.34, -1.0], [0.5, 11.5, 0.0], 46.0, None),
        ('interior', [-0.52, 0.26, -1.0], [3.5, 6.4, 0.0], 20.5, (2, -4.5)),
        ('section', [0.0, 0.0, -1.0], [0.0, 12.8, 0.0], 43.0, (2, 0.0)),
        ('joinery', [0.72, 0.38, -0.92], [0.25, 0.72, -0.15], 4.6, None),
    ]

    def filters(i):
        if i == 1:
            # Golden teak sanctuary interior: gilded teak colonnade, Sihasana Lion Throne, Buddha & stilt forest below!
            cent = tri.mean(1)
            is_roof_gold = (roles == 'gold') & (cent[:, 1] > 10.2)
            return (
                (cent[:, 1] < 11.6)
                & (cent[:, 0] > -6.5)
                & ~is_roof_gold
                & ~np.isin(roles, ['roofTeak', 'roofDark', 'duyin', 'teakWall', 'ground'])
            )
        return np.ones(len(tri), bool)

    render_sheet(name, tri, rgb, views, filters, extra_panels={3: (j_tri, j_rgb)})


if __name__ == '__main__':
    main()
