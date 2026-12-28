"""python -m scripts.neon_stone_mont_saint_michel_plates [--reload]"""
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from core.architecture import neon_stone_mont_saint_michel as monument
from .castle_plates import view

OUT = Path('build/neon-showcase/world-stone')
COLORS = dict(
    tidal_bay='7c949c',
    crag='6c6a64',
    crag_dark='53524d',
    crag_moss='69735a',
    granite='aba69c',
    granite_light='c6c1b7',
    granite_warm='9c9487',
    granite_dark='7a756c',
    slate_roof='485360',
    slate_dark='36404c',
    spire_slate='4c5b6b',
    gold_bright='f2c84f',
)
VARY_ROLES = {'crag', 'crag_dark', 'crag_moss', 'granite', 'granite_light', 'granite_warm', 'slate_roof'}


def export_glb(path, builder):
    scene = trimesh.Scene()
    materials, instances = {}, {}
    for i, (role, mesh) in enumerate(builder()):
        color = COLORS.get(role, 'aba69c')
        if role in VARY_ROLES:
            shift = (i * 19 % 15) - 7
            color = bytes(max(0, min(255, c + shift)) for c in bytes.fromhex(color)).hex()
        if color not in materials:
            metallic = 0.75 if role == 'gold_bright' else 0.0
            rough = 0.25 if role == 'gold_bright' else (0.35 if role == 'tidal_bay' else 0.88)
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
    key_light = np.maximum(0.0, normals @ np.array([0.55, 0.72, -0.42]))
    fill_light = np.maximum(0.0, normals @ np.array([-0.48, -0.28, 0.52]))
    rgb = np.array(colors) * (0.52 + 0.48 * key_light + 0.18 * fill_light)[:, None]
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
    slug = 'mont_saint_michel'
    path = OUT / f'{slug}.glb'
    if '--reload' not in sys.argv:
        export_glb(path, monument.members)
    tri, rgb, roles = reload_glb(path)

    views = [
        ('exterior', [0.68, 0.36, -0.82], [0.0, 26.0, 0.0], 112.0, None),
        ('interior', [0.42, 0.30, -0.95], [0.0, 32.0, 0.0], 74.0, (2, 0.0)),
        ('section', [0.0, 0.0, -1.0], [0.0, 31.0, 0.0], 106.0, (2, 0.0)),
        ('detail', [0.62, 0.28, -0.82], [2.0, 38.0, -6.0], 40.0, None),
    ]

    def filters(i):
        return np.ones(len(tri), dtype=bool)

    render_sheet(slug, 'MONT-SAINT-MICHEL ABBEY', tri, rgb, views, filters)


if __name__ == '__main__':
    main()
