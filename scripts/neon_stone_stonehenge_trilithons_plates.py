"""python -m scripts.neon_stone_stonehenge_trilithons_plates [--reload]"""
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from core.architecture import neon_stone_stonehenge_trilithons as monument
from .castle_plates import view

OUT = Path('build/neon-showcase/world-stone')
COLORS = dict(
    meadow='79875e',
    meadow_dark='63704c',
    inner_turf='79875e',
    detail_turf='7b8960',
    chalk_bank='989e7c',
    chalk_light='cfcbb8',
    sarsen='9e9a8e',
    sarsen_warm='aba493',
    sarsen_lichen='979a7e',
    lintel_light='b8b3a4',
    tenon_stone='c9c4b4',
    bluestone='626c75',
    bluestone_dark='4d5760',
    altar_sandstone='9c7663',
)
VARY_ROLES = {'sarsen', 'sarsen_warm', 'sarsen_lichen', 'lintel_light', 'bluestone', 'bluestone_dark', 'chalk_bank'}


def export_glb(path, builder):
    scene = trimesh.Scene()
    materials, instances = {}, {}
    for i, (role, mesh) in enumerate(builder()):
        color = COLORS.get(role, '9e9a8e')
        if role in VARY_ROLES:
            shift = (i * 19 % 17) - 8
            color = bytes(max(0, min(255, c + shift)) for c in bytes.fromhex(color)).hex()
        if color not in materials:
            materials[color] = trimesh.visual.material.PBRMaterial(
                baseColorFactor=list(bytes.fromhex(color + 'ff')),
                metallicFactor=0.0,
                roughnessFactor=0.92,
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
    key_light = np.maximum(0.0, normals @ np.array([0.65, 0.68, -0.35]))
    fill_light = np.maximum(0.0, normals @ np.array([-0.45, -0.25, 0.55]))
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
    slug = 'stonehenge_trilithons'
    path = OUT / f'{slug}.glb'
    if '--reload' not in sys.argv:
        export_glb(path, monument.members)
    tri, rgb, roles = reload_glb(path)

    views = [
        ('exterior', [0.68, 0.52, 0.72], [2.0, 3.0, 0.0], 86.0, None),
        ('interior', [0.76, 0.34, -0.62], [-2.0, 4.2, 0.0], 34.0, None),
        ('section', [0.0, 0.0, -1.0], [2.0, 4.5, 0.0], 68.0, (2, 0.0)),
        ('detail', [0.85, 0.28, -0.48], [-5.5, 4.8, 0.0], 17.5, None),
    ]

    def filters(i):
        if i == 1:
            c = tri.mean(axis=1)
            return (np.hypot(c[:, 0], c[:, 2]) < 18.0) | (roles == 'inner_turf')
        if i == 3:
            # Close-up of the Great Central Trilithon, Preseli Bluestone Horseshoe & Altar Stone on Salisbury turf!
            c = tri.mean(axis=1)
            return (np.hypot(c[:, 0], c[:, 2]) < 10.6) | (roles == 'detail_turf')
        return np.ones(len(tri), dtype=bool)

    render_sheet(slug, 'STONEHENGE MEGALITHIC HENGE', tri, rgb, views, filters)


if __name__ == '__main__':
    main()
