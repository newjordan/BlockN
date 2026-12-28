"""python -m scripts.neon_stone_st_basil_pokrovsky_plates [--reload]"""
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from core.architecture import neon_stone_st_basil_pokrovsky as monument
from .castle_plates import view

OUT = Path('build/neon-showcase/world-stone')
COLORS = dict(
    plaza='a8a194',
    white_stone='ece5d6',
    brick_red='b34a39',
    brick_light='cc634f',
    brick_dark='8c3528',
    tile_green='2e7c4d',
    dome_cobalt='245494',
    dome_crimson='b82e2b',
    dome_turquoise='278f98',
    gold='dfa934',
    gold_bright='f2c84f',
)
VARY_ROLES = {'brick_red', 'brick_light', 'brick_dark', 'white_stone', 'tile_green'}


def export_glb(path, builder):
    scene = trimesh.Scene()
    materials, instances = {}, {}
    for i, (role, mesh) in enumerate(builder()):
        color = COLORS.get(role, 'b34a39')
        if role in VARY_ROLES:
            shift = (i * 19 % 15) - 7
            color = bytes(max(0, min(255, c + shift)) for c in bytes.fromhex(color)).hex()
        if color not in materials:
            metallic = 0.65 if role.startswith('gold') else 0.0
            rough = 0.28 if role.startswith('gold') else (0.45 if role.startswith('dome_') or role == 'tile_green' else 0.85)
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
    fill_light = np.maximum(0.0, normals @ np.array([0.45, -0.30, 0.55]))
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
    slug = 'st_basil_pokrovsky'
    path = OUT / f'{slug}.glb'
    if '--reload' not in sys.argv:
        export_glb(path, monument.members)
    tri, rgb, roles = reload_glb(path)

    views = [
        ('exterior', [-0.68, 0.34, 0.82], [0.0, 22.5, 0.0], 56.0, None),
        ('interior', [-0.45, 0.28, -0.95], [0.0, 24.0, 0.0], 54.0, (2, 0.35)),
        ('section', [0.0, 0.0, -1.0], [0.0, 23.5, 0.0], 54.0, (2, 0.35)),
        ('detail', [-0.55, 0.25, 0.85], [0.0, 32.0, 0.0], 26.0, None),
    ]

    def filters(i):
        return np.ones(len(tri), dtype=bool)

    render_sheet(slug, "SAINT BASIL'S CATHEDRAL", tri, rgb, views, filters)


if __name__ == '__main__':
    main()
