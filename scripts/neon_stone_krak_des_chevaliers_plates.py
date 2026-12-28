"""python -m scripts.neon_stone_krak_des_chevaliers_plates [--reload]"""
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from core.architecture import neon_stone_krak_des_chevaliers as monument
from .castle_plates import view

OUT = Path('build/neon-showcase/world-stone')
COLORS = dict(
    basalt='68645d',
    basalt_dark='504d47',
    limestone='cfc4ad',
    limestone_light='e2d9c5',
    limestone_warm='c4b497',
    limestone_dark='9c907b',
    glacis='c7ba9e',
    glacis_light='dad0b9',
    courtyard_stone='b8ad99',
    courtyard_light='cdc3b0',
    gothic_stone='ebe4d4',
    hall_roof='a89e8c',
    moat_water='3a6e7c',
)
VARY_ROLES = {'limestone', 'limestone_light', 'limestone_warm', 'glacis', 'glacis_light', 'courtyard_stone'}


def export_glb(path, builder):
    scene = trimesh.Scene()
    materials, instances = {}, {}
    for i, (role, mesh) in enumerate(builder()):
        color = COLORS.get(role, 'cfc4ad')
        if role in VARY_ROLES:
            shift = (i * 19 % 15) - 7
            color = bytes(max(0, min(255, c + shift)) for c in bytes.fromhex(color)).hex()
        if color not in materials:
            rough = 0.25 if role == 'moat_water' else 0.88
            materials[color] = trimesh.visual.material.PBRMaterial(
                baseColorFactor=list(bytes.fromhex(color + 'ff')),
                metallicFactor=0.0,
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
    key_light = np.maximum(0.0, normals @ np.array([-0.52, 0.72, 0.45]))
    fill_light = np.maximum(0.0, normals @ np.array([0.48, -0.30, -0.52]))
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
    slug = 'krak_des_chevaliers'
    path = OUT / f'{slug}.glb'
    if '--reload' not in sys.argv:
        export_glb(path, monument.members)
    tri, rgb, roles = reload_glb(path)

    views = [
        ('exterior', [-0.52, 0.56, 0.85], [0.0, 10.5, 2.0], 102.0, None),
        ('interior', [0.46, 0.44, -0.86], [-1.0, 13.5, 3.0], 56.0, (2, -8.5)),
        ('section', [0.0, 0.0, -1.0], [0.0, 14.0, 0.0], 92.0, (2, 0.0)),
        ('detail', [0.85, 0.32, -0.52], [-8.5, 13.2, -0.5], 25.0, (2, -11.0)),
    ]

    def filters(i):
        if i == 1:
            return roles != 'hall_roof'
        if i == 3:
            c = tri.mean(axis=1)
            return (c[:, 0] < 3.5) & (c[:, 2] < 10.2) & (roles != 'hall_roof')
        return np.ones(len(tri), dtype=bool)

    render_sheet(slug, 'KRAK DES CHEVALIERS', tri, rgb, views, filters)


if __name__ == '__main__':
    main()
