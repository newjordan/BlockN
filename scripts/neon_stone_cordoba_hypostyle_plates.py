"""python -m scripts.neon_stone_cordoba_hypostyle_plates [--reload]"""
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from core.architecture import neon_stone_cordoba_hypostyle as monument
from .castle_plates import view

OUT = Path('build/neon-showcase/world-stone')
COLORS = dict(
    plinth='a8987e',
    marble_floor='dfd7c7',
    courtyard='d5c8b0',
    limestone='d9c6a2',
    limestone_warm='c9b28a',
    limestone_light='e8dcc2',
    ablaq_red='b44638',
    ablaq_white='efe7d6',
    marble_rose='c58c7e',
    jasper_dark='58545c',
    marble_grey='9a9a98',
    marble_cream='e5dac6',
    capital='ebe1cc',
    carving='e3d5b8',
    vault_rib='e8d7b2',
    mosaic_blue='1e4c7c',
    gold='ebb842',
    terracotta='bf6343',
    terracotta_warm='cf724f',
    water='3d8da6',
    trunk='785a3e',
    foliage='447242',
)
VARY_ROLES = {'limestone', 'limestone_warm', 'ablaq_red', 'ablaq_white', 'terracotta', 'terracotta_warm'}


def export_glb(path, builder):
    scene = trimesh.Scene()
    materials, instances = {}, {}
    for i, (role, mesh) in enumerate(builder()):
        color = COLORS.get(role, 'd9c6a2')
        if role in VARY_ROLES:
            shift = (i * 17 % 13) - 6
            color = bytes(max(0, min(255, c + shift)) for c in bytes.fromhex(color)).hex()
        if color not in materials:
            metallic = 0.42 if role == 'gold' else 0.0
            rough = 0.35 if role in ('gold', 'water') else 0.84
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
    slug = 'cordoba_hypostyle'
    path = OUT / f'{slug}.glb'
    if '--reload' not in sys.argv:
        export_glb(path, monument.members)
    tri, rgb, roles = reload_glb(path)

    views = [
        ('exterior', [-0.62, 0.48, -0.92], [0.0, 9.0, 4.0], 98.0, None),
        ('interior', [-0.55, 0.24, -1.0], [1.0, 8.5, 17.5], 50.0, None),
        ('section', [-1.0, 0.0, 0.0], [0.0, 11.0, 5.0], 78.0, (0, 0.0)),
        ('detail', [-0.88, 0.16, -0.62], [-1.5, 9.5, 25.5], 25.0, None),
    ]

    def filters(i):
        c = tri.mean(axis=1)
        if i == 1:
            # Roof-off cutaway straight into the iconic double-tier red-and-white horseshoe-arch forest & star vault!
            return (~np.isin(roles, ['terracotta', 'terracotta_warm'])
                    & (c[:, 2] > -5.5) & (c[:, 0] > -27.5))
        if i == 3:
            # Dramatic close-up of the polychrome double-tier horseshoe arches, Maqsura & Al-Hakam II star vault!
            return (~np.isin(roles, ['terracotta', 'terracotta_warm'])
                    & (c[:, 0] > -9.0) & (c[:, 0] < 6.5) & (c[:, 2] > 16.5))
        return np.ones(len(tri), dtype=bool)

    render_sheet(slug, 'CORDOBA HYPOSTYLE', tri, rgb, views, filters)


if __name__ == '__main__':
    main()
