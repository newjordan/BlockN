"""Export GLB & reloaded-GLB 4-panel architectural plate sheet for Bhutan Punakha Bazham Bridge & Gatehouses.

Run: python -m scripts.neon_timber_punakha_bazham_plates [--reload]
"""
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from core.architecture import neon_timber_punakha_bazham as bazham
from .castle_plates import view

OUT = Path('build/neon-showcase/world-timber')

COLORS = dict(
    river='3d8aa1',
    bank='63784f',
    stone='6e6c66',
    stoneLight='949188',
    whitewash='f0ece1',
    whitewashWarm='e3ddd0',
    kemar='7d2422',
    crimson='a62d26',
    post='962922',
    zhu='b83d28',
    ochre='d99e36',
    turquoise='357c85',
    cedarDark='3d2518',
    cantilever_a='785231',
    cantilever_b='8f633c',
    cantilever_c='a67549',
    binder='593a1f',
    purlin='6e492a',
    shingle='755c45',
    shingleDark='5c4734',
    gold='ebb834',
    goldRoof='d49e22',
)


def export(path, builder):
    scene = trimesh.Scene()
    materials, instances = {}, {}
    for i, (role, mesh) in enumerate(builder()):
        color = COLORS.get(role, '8f633c')
        if role in ('shingle', 'shingleDark', 'stone', 'whitewash', 'cantilever_a', 'cantilever_b'):
            shift = (i * 11 % 11) - 5
            color = bytes(max(0, min(255, c + shift)) for c in bytes.fromhex(color)).hex()
        if color not in materials:
            materials[color] = trimesh.visual.material.PBRMaterial(
                baseColorFactor=list(bytes.fromhex(color + 'ff')),
                metallicFactor=0.35 if role in ('gold', 'goldRoof') else 0.0,
                roughnessFactor=0.40 if role in ('gold', 'goldRoof', 'river') else 0.82,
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


def _exploded_bazham_triangles():
    """Export and reload exploded Bhutanese 3-tier cantilever logs + oak binders + ka-zhu lotus-bracket post."""
    jpath = OUT / 'punakha_bazham_joinery.glb'

    def _joint_builder():
        for role, m in bazham.bhutan_bazham_cantilever_joint():
            mm = m.copy()
            if role == 'cantilever_a':
                mm.apply_translation([0.0, -0.35, 0.0])
            elif role == 'cantilever_c':
                mm.apply_translation([0.0, 0.35, 0.0])
            elif role == 'binder':
                mm.apply_translation([0.0, 0.18 if mm.centroid[1] > 0.5 else -0.18, 0.45])
            elif role == 'post':
                mm.apply_translation([0.0, 0.55, 0.0])
            elif role == 'zhu':
                mm.apply_translation([0.0, 0.96, 0.0])
            elif role == 'purlin':
                mm.apply_translation([0.0, 1.38, 0.0])
            yield role, mm

    export(jpath, _joint_builder)
    tri, rgb, _ = reload_glb(jpath)
    return tri, rgb


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    name = 'punakha_bazham'
    path = OUT / f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path, bazham.members)
    tri, rgb, roles = reload_glb(path)
    j_tri, j_rgb = _exploded_bazham_triangles()

    views = [
        ('exterior', [-0.46, 0.30, -1.0], [0.0, 8.2, 0.0], 54.0, None),
        ('interior', [-0.95, 0.24, -0.45], [-2.5, 6.2, 0.0], 17.5, (2, -2.5)),
        ('section', [0.0, 0.0, -1.0], [0.0, 8.8, 0.0], 50.0, (2, 0.0)),
        ('joinery', [0.58, 0.28, 0.88], [0.0, 1.65, 0.12], 5.2, None),
    ]

    def filters(i):
        if i == 1:
            # Cutaway straight along the covered Bhutanese gallery bridge & stepped 7-tier cantilever
            # logs spanning over the turquoise Mo Chhu river into the far whitewashed gatehouse!
            cent = tri.mean(1)
            return (
                (cent[:, 0] > -15.0)
                & (cent[:, 0] < 24.0)
                & (cent[:, 1] < 10.05)
                & ~np.isin(roles, ['shingle', 'shingleDark', 'stoneLight', 'goldRoof'])
            )
        return np.ones(len(tri), bool)

    render_sheet(name, tri, rgb, views, filters, extra_panels={3: (j_tri, j_rgb)})


if __name__ == '__main__':
    main()
