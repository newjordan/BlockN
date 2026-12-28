"""python -m scripts.neon_stone_florence_cupola_plates [--reload]"""
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from core.architecture import neon_stone_florence_cupola as monument
from .castle_plates import view

OUT = Path('build/neon-showcase/world-stone')
COLORS = dict(
    marble='ece5d7',
    marble_bright='f7f3ea',
    prato_green='385445',
    pink_marble='d6a397',
    pietra_serena='8a8d8e',
    brick_inner='c27a5b',
    fresco='cfa87a',
    terracotta='bf5d40',
    terracotta_warm='cf6d4d',
    gold='ebb842',
)
VARY_ROLES = {'terracotta', 'terracotta_warm', 'brick_inner', 'fresco', 'marble'}


def export_glb(path, builder):
    scene = trimesh.Scene()
    materials, instances = {}, {}
    for i, (role, mesh) in enumerate(builder()):
        color = COLORS.get(role, 'e8e1d3')
        if role in VARY_ROLES:
            shift = (i * 19 % 15) - 7
            color = bytes(max(0, min(255, c + shift)) for c in bytes.fromhex(color)).hex()
        if color not in materials:
            metallic = 0.45 if role == 'gold' else 0.0
            rough = 0.35 if role == 'gold' else 0.82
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
    slug = 'florence_cupola'
    path = OUT / f'{slug}.glb'
    if '--reload' not in sys.argv:
        export_glb(path, monument.members)
    tri, rgb, roles = reload_glb(path)

    views = [
        ('exterior', [0.68, 0.36, -0.92], [-4.0, 50.0, 0.0], 124.0, None),
        ('interior', [-0.46, 0.24, -1.0], [-2.0, 54.0, 2.0], 106.0, (2, 0.0)),
        ('section', [0.0, 0.0, -1.0], [-3.0, 53.0, 0.0], 120.0, (2, 0.0)),
        ('detail', [0.46, 0.18, -1.0], [1.0, 81.5, 2.0], 54.0, (2, 0.0)),
    ]

    def filters(i):
        if i == 3:
            # Cutaway closeup of double-shell cupola inter-shell ribs, walkways, white marble ribs & Brunelleschi's lantern!
            c = tri.mean(axis=1)
            return (c[:, 1] > 48.0) & (np.abs(c[:, 0]) < 26.0)
        return np.ones(len(tri), dtype=bool)

    render_sheet(slug, 'FLORENCE DUOMO CUPOLA', tri, rgb, views, filters)


if __name__ == '__main__':
    main()
