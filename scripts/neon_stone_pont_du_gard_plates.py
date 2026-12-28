"""python -m scripts.neon_stone_pont_du_gard_plates [--reload]"""
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from core.architecture import neon_stone_pont_du_gard as monument
from .castle_plates import view

OUT = Path('build/neon-showcase/world-stone')
COLORS = dict(
    limestone='d9c49e',
    limestone_warm='ceb386',
    limestone_dark='ae9672',
    voussoir='dfc9a0',
    cornice='e8d9bc',
    boss='c3a77b',
    specus_mortar='b48973',
    water='3d899e',
    gorge_a='a89982',
    gorge_b='8e816d',
    gorge_light='c2b59c',
)
VARY_ROLES = {'limestone', 'limestone_warm', 'limestone_dark', 'voussoir', 'cornice', 'gorge_a', 'gorge_b'}


def export_glb(path, builder):
    scene = trimesh.Scene()
    materials, instances = {}, {}
    for i, (role, mesh) in enumerate(builder()):
        color = COLORS.get(role, 'd4be96')
        if role in VARY_ROLES:
            shift = (i * 19 % 17) - 8
            color = bytes(max(0, min(255, c + shift)) for c in bytes.fromhex(color)).hex()
        if color not in materials:
            rough = 0.25 if role == 'water' else 0.88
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
    slug = 'pont_du_gard'
    path = OUT / f'{slug}.glb'
    if '--reload' not in sys.argv:
        export_glb(path, monument.members)
    tri, rgb, roles = reload_glb(path)

    views = [
        ('exterior', [-0.46, 0.24, -1.0], [0.0, 24.0, 0.0], 246.0, None),
        ('interior', [-0.62, 0.28, -0.82], [-34.0, 27.0, 0.0], 64.0, (0, -48.0)),
        ('section', [0.0, 0.0, -1.0], [0.0, 25.0, 0.0], 270.0, None),
        ('detail', [-0.72, 0.34, -0.78], [-44.0, 44.5, 0.0], 22.0, (0, -50.0)),
    ]

    def filters(i):
        if i == 3:
            # Closeup cutaway of Tier-2/3 voussoir arches, scaffolding bosses, and covered trapezoidal water specus!
            c = tri.mean(axis=1)
            return (c[:, 0] > -64.0) & (c[:, 0] < -22.0) & (c[:, 1] > 21.0)
        return np.ones(len(tri), dtype=bool)

    render_sheet(slug, 'PONT DU GARD AQUEDUCT', tri, rgb, views, filters)


if __name__ == '__main__':
    main()
