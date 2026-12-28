"""Export GLB & reloaded-GLB 4-panel architectural plate sheet for Lucerne Kapellbruecke & Wasserturm.

Run: python -m scripts.neon_timber_luzern_kapellbruecke_plates [--reload]
"""
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from core.architecture import neon_timber_luzern_kapellbruecke as luzern
from .castle_plates import view

OUT = Path('build/neon-showcase/world-timber')

COLORS = dict(
    river='3c849e',
    quay='969188',
    stone='9c9488',
    stoneLight='b3aba0',
    stoneDark='6e6961',
    pile='614732',
    joch='785639',
    brace='8c6543',
    stringer='855f3d',
    post='704f32',
    purlin='7d593a',
    oakLight='9c734c',
    oakDark='453121',
    foliage='49753c',
    geranium='c92c2c',
    paintingCream='ede0c2',
    paintingRed='a83428',
    paintingGold='d9a738',
    tile='a34b2e',
    tileDark='823820',
    gold='f0c03e',
)


def export(path, builder):
    scene = trimesh.Scene()
    materials, instances = {}, {}
    for i, (role, mesh) in enumerate(builder()):
        color = COLORS.get(role, '855f3d')
        if role in ('tile', 'tileDark', 'stone', 'stoneLight', 'oakLight'):
            shift = (i * 11 % 11) - 5
            color = bytes(max(0, min(255, c + shift)) for c in bytes.fromhex(color)).hex()
        if color not in materials:
            materials[color] = trimesh.visual.material.PBRMaterial(
                baseColorFactor=list(bytes.fromhex(color + 'ff')),
                metallicFactor=0.45 if role == 'gold' else 0.0,
                roughnessFactor=0.35 if role in ('gold', 'river') else 0.84,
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


def _exploded_alpine_trestle_triangles():
    """Export and reload exploded Swiss Kapellbruecke oak pile + Joch cap-beam + sway brace + stringer + post."""
    jpath = OUT / 'luzern_kapellbruecke_joinery.glb'

    def _joint_builder():
        for role, m in luzern.alpine_trestle_kingpost_joint():
            mm = m.copy()
            if role == 'joch':
                mm.apply_translation([0.0, 0.36, 0.0])
            elif role == 'brace':
                mm.apply_translation([0.0, 0.0, 0.36])
            elif role == 'stringer':
                mm.apply_translation([0.0, 0.78, 0.0])
            elif role == 'post':
                mm.apply_translation([0.0, 1.18, 0.0])
            elif role == 'purlin':
                mm.apply_translation([0.0, 1.62, 0.0])
            yield role, mm

    export(jpath, _joint_builder)
    tri, rgb, _ = reload_glb(jpath)
    return tri, rgb


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    name = 'luzern_kapellbruecke'
    path = OUT / f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path, luzern.members)
    tri, rgb, roles = reload_glb(path)
    j_tri, j_rgb = _exploded_alpine_trestle_triangles()

    views = [
        ('exterior', [-0.48, 0.32, -1.0], [0.0, 11.5, 1.5], 54.0, None),
        ('interior', [-0.92, 0.22, -0.45], [-2.0, 5.2, -2.2], 16.5, None),
        ('section', [0.0, 0.0, -1.0], [0.0, 14.5, 2.0], 50.0, (2, -2.2)),
        ('joinery', [0.68, 0.26, 0.80], [0.0, 2.60, 0.15], 6.4, None),
    ]

    def filters(i):
        if i == 1:
            # Cutaway straight along the covered Kapellbruecke promenade showing the oak pile-trestle
            # bents, geranium-draped railings, medieval king-post trusses & painted Giebelbilder gable panels!
            cent = tri.mean(1)
            return (
                (cent[:, 0] > -16.0)
                & (cent[:, 0] < 16.0)
                & (cent[:, 2] < 4.0)
                & ~np.isin(roles, ['tile', 'tileDark'])
            )
        return np.ones(len(tri), bool)

    render_sheet(name, tri, rgb, views, filters, extra_panels={3: (j_tri, j_rgb)})


if __name__ == '__main__':
    main()
