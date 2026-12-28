"""python -m scripts.neon_stone_chartres_choir_plates [--reload]"""
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from core.architecture import neon_stone_chartres_choir as monument
from .castle_plates import view

OUT = Path('build/neon-showcase/world-stone')
COLORS = dict(
    plinth='a89e8c',
    floor='d8d0c0',
    limestone='d7cebc',
    limestone_warm='c9beaa',
    limestone_light='e8e1d1',
    limestone_dark='a59c8b',
    carving='e3dac7',
    flyer='dcd3c1',
    spoke='e7dfd0',
    vault_rib='eae2d2',
    vault_web='cfc5b2',
    stained_blue='1d498a',
    stained_ruby='8f2836',
    copper_roof='4e8777',
    gold='e8b842',
)
VARY_ROLES = {'limestone', 'limestone_warm', 'limestone_light', 'flyer', 'vault_web', 'copper_roof'}


def export_glb(path, builder):
    scene = trimesh.Scene()
    materials, instances = {}, {}
    for i, (role, mesh) in enumerate(builder()):
        color = COLORS.get(role, 'd7cebc')
        if role in VARY_ROLES:
            shift = (i * 17 % 13) - 6
            color = bytes(max(0, min(255, c + shift)) for c in bytes.fromhex(color)).hex()
        if color not in materials:
            metallic = 0.35 if role == 'gold' else (0.15 if role == 'copper_roof' else 0.0)
            rough = 0.35 if role in ('gold', 'stained_blue', 'stained_ruby') else 0.85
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
    slug = 'chartres_choir'
    path = OUT / f'{slug}.glb'
    if '--reload' not in sys.argv:
        export_glb(path, monument.members)
    tri, rgb, roles = reload_glb(path)

    views = [
        ('exterior', [0.68, 0.36, -0.88], [3.0, 23.0, 0.0], 96.0, None),
        ('interior', [-0.75, 0.18, -0.68], [-2.0, 20.5, 2.0], 56.0, (0, -18.0)),
        ('section', [-1.0, 0.0, 0.0], [0.0, 24.5, 0.0], 70.0, (0, -9.2)),
        ('detail', [-0.65, 0.16, -0.92], [-5.5, 27.5, -14.0], 28.0, None),
    ]

    def filters(i):
        c = tri.mean(axis=1)
        if i == 1:
            # Cutaway looking straight down the soaring quadripartite rib-vaulted High Gothic choir & stained-glass apse!
            return ~np.isin(roles, ['copper_roof']) & (c[:, 1] < 43.0)
        if i == 3:
            # Closeup of Chartres' double-tier wheel-spoke flying buttresses, crocketed pinnacles & rose clerestory!
            return (c[:, 0] > -21.0) & (c[:, 0] < 6.0) & (c[:, 2] < -4.0) & (c[:, 1] > 12.0)
        return np.ones(len(tri), dtype=bool)

    render_sheet(slug, 'CHARTRES GOTHIC CHOIR', tri, rgb, views, filters)


if __name__ == '__main__':
    main()
