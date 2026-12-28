"""python -m scripts.neon_stone_karnak_hypostyle_plates [--reload]"""
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from core.architecture import neon_stone_karnak_hypostyle as monument
from .castle_plates import view

OUT = Path('build/neon-showcase/world-stone')
COLORS = dict(
    plinth='b39a74',
    pavement='dac39c',
    sandstone='d9bc8c',
    sandstone_warm='c9a776',
    sandstone_light='e8d0a4',
    sandstone_dark='a9895e',
    pylon='d4b483',
    papyrus_capital='dec493',
    carving='e3cb9d',
    architrave='e2c99c',
    roof_slab='d2b78a',
    clerestory_grille='ebe0c5',
    granite_pink='c48573',
    gold='ebb842',
)
VARY_ROLES = {'sandstone', 'sandstone_warm', 'pylon', 'roof_slab', 'papyrus_capital', 'architrave'}


def export_glb(path, builder):
    scene = trimesh.Scene()
    materials, instances = {}, {}
    for i, (role, mesh) in enumerate(builder()):
        color = COLORS.get(role, 'd9bc8c')
        if role in VARY_ROLES:
            shift = (i * 19 % 15) - 7
            color = bytes(max(0, min(255, c + shift)) for c in bytes.fromhex(color)).hex()
        if color not in materials:
            metallic = 0.45 if role == 'gold' else 0.0
            rough = 0.30 if role == 'gold' else 0.88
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
    slug = 'karnak_hypostyle'
    path = OUT / f'{slug}.glb'
    if '--reload' not in sys.argv:
        export_glb(path, monument.members)
    tri, rgb, roles = reload_glb(path)

    views = [
        ('exterior', [-0.72, 0.44, -0.82], [-5.0, 13.0, 0.0], 112.0, None),
        ('interior', [-0.58, 0.24, -0.92], [-2.0, 13.5, 4.0], 56.0, (2, 0.0)),
        ('section', [-1.0, 0.0, 0.0], [0.0, 14.0, 0.0], 86.0, (0, -3.5)),
        ('detail', [-0.62, 0.18, -0.92], [-3.5, 16.8, 6.5], 24.0, (2, -2.0)),
    ]

    def filters(i):
        c = tri.mean(axis=1)
        if i == 1:
            # Roof-off interior cutaway exposing the 96-column papyrus forest & stone clerestory grilles!
            return ~np.isin(roles, ['roof_slab']) & (c[:, 0] > -30.0)
        if i == 3:
            # Closeup of the colossal open-papyrus bell capitals, closed-papyrus wing columns & stone clerestory grilles!
            return (~np.isin(roles, ['roof_slab'])
                    & (c[:, 0] > -20.0) & (c[:, 0] < 14.0) & (c[:, 2] < 22.0))
        return np.ones(len(tri), dtype=bool)

    render_sheet(slug, 'KARNAK HYPOSTYLE HALL', tri, rgb, views, filters)


if __name__ == '__main__':
    main()
