"""python -m scripts.neon_stone_qutb_minar_delhi_plates [--reload]"""
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from core.architecture import neon_stone_qutb_minar_delhi as monument
from .castle_plates import view

OUT = Path('build/neon-showcase/world-stone')
COLORS = dict(
    plaza='c8b99f',
    sandstone_red='b65a42',
    sandstone_warm='c97352',
    sandstone_light='dba17a',
    sandstone_dark='8c412e',
    inscrip_band='d9b88c',
    marble_white='eeeae0',
    marble_cream='dfd8ca',
    iron_pillar='46494f',
    gold_finial='f0c446',
)
VARY_ROLES = {'sandstone_red', 'sandstone_warm', 'sandstone_light', 'marble_white', 'marble_cream'}


def export_glb(path, builder):
    scene = trimesh.Scene()
    materials, instances = {}, {}
    for i, (role, mesh) in enumerate(builder()):
        color = COLORS.get(role, 'b65a42')
        if role in VARY_ROLES:
            shift = (i * 19 % 15) - 7
            color = bytes(max(0, min(255, c + shift)) for c in bytes.fromhex(color)).hex()
        if color not in materials:
            metallic = 0.72 if role in ('gold_finial', 'iron_pillar') else 0.0
            rough = 0.28 if role == 'gold_finial' else (0.45 if role == 'iron_pillar' else 0.86)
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
    fill_light = np.maximum(0.0, normals @ np.array([-0.45, -0.30, 0.55]))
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
    slug = 'qutb_minar_delhi'
    path = OUT / f'{slug}.glb'
    if '--reload' not in sys.argv:
        export_glb(path, monument.members)
    tri, rgb, roles = reload_glb(path)

    views = [
        ('exterior', [0.70, 0.32, 0.72], [2.0, 31.0, 0.0], 96.0, None),
        ('interior', [0.42, 0.25, -0.92], [0.0, 34.0, 0.0], 82.0, (2, 0.0)),
        ('section', [0.0, 0.0, -1.0], [2.0, 34.0, 0.0], 92.0, (2, 0.0)),
        ('detail', [0.68, 0.24, 0.72], [0.0, 38.0, 0.0], 30.0, None),
    ]

    def filters(i):
        return np.ones(len(tri), dtype=bool)

    render_sheet(slug, 'QUTB MINAR & ALAI DARWAZA', tri, rgb, views, filters)


if __name__ == '__main__':
    main()
