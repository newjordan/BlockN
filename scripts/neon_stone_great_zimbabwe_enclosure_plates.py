"""python -m scripts.neon_stone_great_zimbabwe_enclosure_plates [--reload]"""
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from core.architecture import neon_stone_great_zimbabwe_enclosure as monument
from .castle_plates import view

OUT = Path('build/neon-showcase/world-stone')
COLORS = dict(
    savanna='9c946b',
    granite='9e9a90',
    granite_light='b8b3a6',
    granite_warm='a89f8e',
    granite_dark='79766e',
    granite_lichen='9c9b78',
    chevron_light='cbc4b2',
    monolith='8f8b82',
    soapstone='7c877e',
    soapstone_light='9aa69b',
    daga='b88a63',
    daga_dark='946d4c',
)
VARY_ROLES = {'granite', 'granite_light', 'granite_warm', 'granite_lichen', 'chevron_light', 'daga'}


def export_glb(path, builder):
    scene = trimesh.Scene()
    materials, instances = {}, {}
    for i, (role, mesh) in enumerate(builder()):
        color = COLORS.get(role, '9e9a90')
        if role in VARY_ROLES:
            shift = (i * 19 % 17) - 8
            color = bytes(max(0, min(255, c + shift)) for c in bytes.fromhex(color)).hex()
        if color not in materials:
            materials[color] = trimesh.visual.material.PBRMaterial(
                baseColorFactor=list(bytes.fromhex(color + 'ff')),
                metallicFactor=0.0,
                roughnessFactor=0.90,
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
    slug = 'great_zimbabwe_enclosure'
    path = OUT / f'{slug}.glb'
    if '--reload' not in sys.argv:
        export_glb(path, monument.members)
    tri, rgb, roles = reload_glb(path)

    views = [
        ('exterior', [0.62, 0.62, 0.78], [0.0, 5.0, 0.0], 102.0, None),
        ('interior', [-0.45, 0.48, -0.92], [12.0, 6.0, 8.0], 46.0, (2, -2.0)),
        ('section', [0.0, 0.0, -1.0], [2.0, 6.5, 0.0], 92.0, (2, 9.8)),
        ('detail', [-0.55, 0.34, -0.88], [16.5, 5.8, 9.5], 24.0, None),
    ]

    def filters(i):
        if i == 3:
            # Closeup of the 10.6 m battered Conical Tower, Soapstone Zimbabwe Bird platform & SE chevron wall!
            c = tri.mean(axis=1)
            return (c[:, 0] > 8.5) & (c[:, 2] > -2.0)
        return np.ones(len(tri), dtype=bool)

    render_sheet(slug, 'GREAT ZIMBABWE ENCLOSURE', tri, rgb, views, filters)


if __name__ == '__main__':
    main()
