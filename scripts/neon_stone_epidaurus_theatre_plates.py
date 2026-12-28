"""python -m scripts.neon_stone_epidaurus_theatre_plates [--reload]"""
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from core.architecture import neon_stone_epidaurus_theatre as monument
from .castle_plates import view

OUT = Path('build/neon-showcase/world-stone')
COLORS = dict(
    earth_dark='8c836e',
    orchestra='c9be9e',
    hillside='7c8062',
    hillside_olive='6a7352',
    limestone='d3cab8',
    limestone_light='e2dbc9',
    limestone_warm='c5b9a2',
    limestone_dark='9e9482',
    marble_white='eee9de',
    marble_cream='e0d8c6',
    terracotta_roof='b86646',
    terracotta_panel='9e5438',
)
VARY_ROLES = {'limestone', 'limestone_light', 'limestone_warm', 'hillside', 'hillside_olive', 'marble_cream'}


def export_glb(path, builder):
    scene = trimesh.Scene()
    materials, instances = {}, {}
    for i, (role, mesh) in enumerate(builder()):
        color = COLORS.get(role, 'd3cab8')
        if role in VARY_ROLES:
            shift = (i * 19 % 15) - 7
            color = bytes(max(0, min(255, c + shift)) for c in bytes.fromhex(color)).hex()
        if color not in materials:
            materials[color] = trimesh.visual.material.PBRMaterial(
                baseColorFactor=list(bytes.fromhex(color + 'ff')),
                metallicFactor=0.0,
                roughnessFactor=0.88,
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
    key_light = np.maximum(0.0, normals @ np.array([-0.55, 0.72, 0.42]))
    fill_light = np.maximum(0.0, normals @ np.array([0.48, -0.28, -0.52]))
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
    slug = 'epidaurus_theatre'
    path = OUT / f'{slug}.glb'
    if '--reload' not in sys.argv:
        export_glb(path, monument.members)
    tri, rgb, roles = reload_glb(path)

    views = [
        ('exterior', [0.58, 0.56, 0.85], [0.0, 9.0, -14.0], 136.0, None),
        ('interior', [-0.45, 0.42, -0.88], [0.0, 7.0, 6.0], 66.0, None),
        ('section', [-1.0, 0.0, 0.0], [0.0, 11.5, -18.0], 102.0, (0, 0.0)),
        ('detail', [0.52, 0.32, -0.82], [-5.0, 4.8, 8.5], 34.0, None),
    ]

    def filters(i):
        if i in (1, 3):
            # View from the acoustic Koilon looking down onto Orchestra, Thymele, Parodoi & Ionic Proskenion!
            c = tri.mean(axis=1)
            return c[:, 2] > -24.0
        return np.ones(len(tri), dtype=bool)

    render_sheet(slug, 'THEATRE OF EPIDAURUS', tri, rgb, views, filters)


if __name__ == '__main__':
    main()
