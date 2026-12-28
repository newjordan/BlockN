"""python -m scripts.neon_stone_petra_khazneh_plates [--reload]"""
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from core.architecture import neon_stone_petra_khazneh as monument
from .castle_plates import view

OUT = Path('build/neon-showcase/world-stone')
COLORS = dict(
    sand='d6b995',
    rose='c97c65',
    rose_light='dfa087',
    rose_deep='a95d4a',
    carving='e3ad92',
    cliff_a='b56852',
    cliff_b='9c5443',
    cliff_c='c78469',
    cliff_d='87473b',
)
VARY_ROLES = {'rose', 'rose_light', 'rose_deep', 'carving', 'cliff_a', 'cliff_b', 'cliff_c', 'cliff_d'}


def export_glb(path, builder):
    scene = trimesh.Scene()
    materials, instances = {}, {}
    for i, (role, mesh) in enumerate(builder()):
        color = COLORS.get(role, 'c27a64')
        if role in VARY_ROLES:
            shift = (i * 19 % 17) - 8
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
    key_light = np.maximum(0.0, normals @ np.array([-0.48, 0.72, -0.50]))
    fill_light = np.maximum(0.0, normals @ np.array([0.52, -0.22, 0.45]))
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
    slug = 'petra_khazneh'
    path = OUT / f'{slug}.glb'
    if '--reload' not in sys.argv:
        export_glb(path, monument.members)
    tri, rgb, roles = reload_glb(path)

    views = [
        ('exterior', [-0.42, 0.14, -1.0], [0.0, 22.5, 4.0], 70.0, None),
        ('interior', [-0.82, 0.20, -0.58], [3.0, 21.5, 9.5], 56.0, (0, 0.0)),
        ('section', [-1.0, 0.0, 0.0], [0.0, 23.0, 8.5], 58.0, (0, 0.0)),
        ('detail', [-0.26, 0.08, -1.0], [0.0, 32.2, 0.5], 22.5, None),
    ]

    def filters(i):
        if i == 3:
            # Closeup of the Upper Order: Broken Pediments, Cylindrical Corinthian Tholos, Tent Roof & Carved Urn
            c = tri.mean(axis=1)
            return (np.abs(c[:, 0]) < 15.0) & (c[:, 1] > 18.0) & (c[:, 1] < 44.5) & (c[:, 2] < 6.0)
        return np.ones(len(tri), dtype=bool)

    render_sheet(slug, 'PETRA AL-KHAZNEH', tri, rgb, views, filters)


if __name__ == '__main__':
    main()
