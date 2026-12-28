"""python -m scripts.neon_stone_alhambra_lions_plates [--reload]"""
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from core.architecture import neon_stone_alhambra_lions as monument
from .castle_plates import view

OUT = Path('build/neon-showcase/world-stone')
COLORS = dict(
    plinth='b3a38c',
    marble='ece5d7',
    marble_bright='f7f3ea',
    stucco='e5d6bc',
    stucco_light='f0e4cd',
    sebka='d9c49e',
    azulejo='256f7c',
    cedar='7a5337',
    water='3994ad',
    terracotta='bf6242',
    terracotta_warm='cf724f',
    muqarnas_ivory='f2e7d0',
    muqarnas_gold='e6b94c',
    muqarnas_blue='2a568a',
    gold='ebb842',
)
VARY_ROLES = {'marble', 'stucco', 'sebka', 'terracotta', 'terracotta_warm', 'muqarnas_ivory', 'azulejo'}


def export_glb(path, builder):
    scene = trimesh.Scene()
    materials, instances = {}, {}
    for i, (role, mesh) in enumerate(builder()):
        color = COLORS.get(role, 'e5d6bc')
        if role in VARY_ROLES:
            shift = (i * 17 % 13) - 6
            color = bytes(max(0, min(255, c + shift)) for c in bytes.fromhex(color)).hex()
        if color not in materials:
            metallic = 0.42 if role == 'gold' else 0.0
            rough = 0.30 if role in ('gold', 'water', 'azulejo') else 0.80
            materials[color] = trimesh.visual.material.PBRMaterial(
                baseColorFactor=list(bytes.fromhex(color + 'ff')),
                metallicFactor=metallic,
                roughnessFactor=rough,
            )
        mesh = mesh.copy()
        mesh.visual = trimesh.visual.TextureVisuals(material=materials[color])
        name = f'{path.stem}.{role}.{i}'
        origin = mesh.vertices[0].copy()
        mesh.apply_translation(-origin)
        sig = (color, mesh.vertices.round(6).tobytes(), mesh.faces.tobytes())
        transform = trimesh.transformations.translation_matrix(origin)
        if sig in instances:
            scene.graph.update(frame_to=name, matrix=transform, geometry=instances[sig])
        else:
            instances[sig] = name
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
            assert m.is_volume, node
            verified.add(key)
        triangles.append(trimesh.transform_points(m.vertices, matrix)[m.faces])
        colors.extend([m.visual.material.main_color[:3]] * len(m.faces))
        roles.extend([node.split('.')[1]] * len(m.faces))
    tri = np.concatenate(triangles)
    normals = trimesh.triangles.normals(tri)[0]
    key_light = np.maximum(0.0, normals @ np.array([-0.55, 0.72, -0.42]))
    fill_light = np.maximum(0.0, normals @ np.array([0.45, -0.35, 0.55]))
    rgb = np.array(colors) * (0.52 + 0.48 * key_light + 0.16 * fill_light)[:, None]
    print(f'{path.stem}: {len(triangles)} solid members; {len(tri)} triangles')
    return tri, rgb, np.array(roles)


def render_sheet(slug, title, tri, rgb, views, filters):
    sheet = Image.new('RGB', (1200, 1260), '#20262e')
    for i, (label, eye, center, span, cut) in enumerate(views):
        keep = filters(i)
        img = view(tri[keep], rgb[keep], eye, center, span, (1200, 1200), cut)
        img.save(OUT / f'{slug}-{label}.png')
        x, y = (i % 2) * 600, (i // 2) * 630
        sheet.paste(img.resize((600, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text(
            (x + 15, y + 604),
            f'0{i + 1}   /   {title}   /   {label.upper()}',
            fill='#ece7dc',
            font_size=15,
        )
    sheet.save(OUT / f'{slug}.png')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    slug = 'alhambra_lions'
    path = OUT / f'{slug}.glb'
    if '--reload' not in sys.argv:
        export_glb(path, monument.members)
    tri, rgb, roles = reload_glb(path)

    views = [
        ('exterior', [-0.62, 0.56, -0.88], [0.0, 6.0, 0.0], 56.0, None),
        ('interior', [-0.55, 0.34, -0.92], [1.0, 6.2, 4.0], 34.0, (2, 0.0)),
        ('section', [-1.0, 0.0, 0.0], [0.0, 8.2, 0.0], 48.0, (0, 0.0)),
        ('detail', [-0.46, -0.34, -0.88], [0.0, 13.0, 15.6], 11.2, (2, 15.6)),
    ]

    def filters(i):
        if i == 3:
            # Upward-angled closeup right into the Hall of the Two Sisters 8-pointed star honeycomb muqarnas dome!
            c = tri.mean(axis=1)
            return (~np.isin(roles, ['terracotta', 'terracotta_warm', 'gold'])
                    & (c[:, 2] > 10.5) & (np.abs(c[:, 0]) < 6.0) & (c[:, 1] > 6.0))
        return np.ones(len(tri), dtype=bool)

    render_sheet(slug, 'ALHAMBRA COURT OF LIONS', tri, rgb, views, filters)


if __name__ == '__main__':
    main()
