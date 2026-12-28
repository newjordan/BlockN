"""python -m scripts.neon_stone_potala_lhasa_plates [--reload]"""
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from core.architecture import neon_stone_potala_lhasa as monument
from .castle_plates import view

OUT = Path('build/neon-showcase/world-stone')
COLORS = dict(
    valley='a89d86',
    crag='7a7064',
    crag_dark='5e564d',
    crag_light='918678',
    white_wall='efeae0',
    white_warm='e2dace',
    stair_stone='d6cebf',
    ochre_yellow='d9a84c',
    ochre_warm='c4933b',
    red_palace='8f312b',
    red_dark='73241f',
    penbe_crimson='5c1c1a',
    window_black='262426',
    window_hood='3c3638',
    gold_roof='dfa832',
    gold_bright='f2c84f',
    gold_trim='e5b842',
    hall_floor='c9ba9e',
)
VARY_ROLES = {'crag', 'crag_dark', 'crag_light', 'white_wall', 'white_warm', 'red_palace', 'red_dark'}


def export_glb(path, builder):
    scene = trimesh.Scene()
    materials, instances = {}, {}
    for i, (role, mesh) in enumerate(builder()):
        color = COLORS.get(role, 'efeae0')
        if role in VARY_ROLES:
            shift = (i * 19 % 13) - 6
            color = bytes(max(0, min(255, c + shift)) for c in bytes.fromhex(color)).hex()
        if color not in materials:
            metallic = 0.72 if role.startswith('gold') else 0.0
            rough = 0.25 if role.startswith('gold') else 0.88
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
    slug = 'potala_lhasa'
    path = OUT / f'{slug}.glb'
    if '--reload' not in sys.argv:
        export_glb(path, monument.members)
    tri, rgb, roles = reload_glb(path)

    views = [
        ('exterior', [-0.52, 0.34, 0.88], [0.0, 23.0, 4.0], 112.0, None),
        ('interior', [-0.36, 0.24, -0.94], [0.5, 31.0, -1.0], 46.0, (2, -5.0)),
        ('section', [0.0, 0.0, -1.0], [0.0, 26.0, 0.0], 98.0, (2, -1.5)),
        ('detail', [-0.35, 0.22, 0.92], [0.5, 36.0, 4.0], 42.0, None),
    ]

    def filters(i):
        return np.ones(len(tri), dtype=bool)

    render_sheet(slug, 'POTALA PALACE OF LHASA', tri, rgb, views, filters)


if __name__ == '__main__':
    main()
