"""Export GLB & reloaded-GLB 4-panel architectural plate sheet for Finland Petajavesi Old Log Church.

Run: python -m scripts.neon_timber_petajavesi_church_plates [--reload]
"""
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from core.architecture import neon_timber_petajavesi_church as peta
from .castle_plates import view

OUT = Path('build/neon-showcase/world-timber')

COLORS = dict(
    ground='627850',
    lake='3b7694',
    stone='787570',
    pine='9e8368',
    pineWarm='8c7258',
    pineDark='5e4a38',
    pineFloor='ab8c68',
    log_x0='a68767',
    log_z0='8f7154',
    log_x1='b59574',
    log_z1='9c7e5f',
    dowel='d9c098',
    redRib='a83428',
    trim='ebe6dc',
    glass='4b6c85',
    shingle='383330',
    shingleDark='262321',
    gold='e8bc3c',
)


def export(path, builder):
    scene = trimesh.Scene()
    materials, instances = {}, {}
    for i, (role, mesh) in enumerate(builder()):
        color = COLORS.get(role, '9e8368')
        if role in ('shingle', 'shingleDark', 'pine', 'pineWarm'):
            shift = (i * 11 % 11) - 5
            color = bytes(max(0, min(255, c + shift)) for c in bytes.fromhex(color)).hex()
        if color not in materials:
            materials[color] = trimesh.visual.material.PBRMaterial(
                baseColorFactor=list(bytes.fromhex(color + 'ff')),
                metallicFactor=0.45 if role == 'gold' else 0.0,
                roughnessFactor=0.35 if role in ('gold', 'lake', 'glass') else 0.86,
            )
        mesh.visual = trimesh.visual.TextureVisuals(material=materials[color])
        name = f'{path.stem}.{role}.{i}'
        origin = mesh.vertices[0].copy()
        mesh.apply_translation(-origin)
        signature = (color, mesh.vertices.round(6).tobytes(), mesh.faces.tobytes())
        transform = trimesh.transformations.translation_matrix(origin)
        if signature in instances:
            scene.graph.update(frame_to=name, matrix=transform, geometry=instances[signature])
        else:
            instances[signature] = name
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
            assert m.is_volume, f'Non-volume mesh: {node}'
            verified.add(key)
        triangles.append(trimesh.transform_points(m.vertices, matrix)[m.faces])
        colors.extend([m.visual.material.main_color[:3]] * len(m.faces))
        roles.extend([node.split('.')[1]] * len(m.faces))
    tri = np.concatenate(triangles)
    normals = trimesh.triangles.normals(tri)[0]
    shade = 0.56 + 0.50 * np.maximum(0.0, normals @ [-0.52, 0.72, -0.46])
    rgb = np.array(colors) * shade[:, None]
    print(f'{path.stem}: {len(triangles)} solid members; {len(tri)} triangles')
    return tri, rgb, np.array(roles)


def render_sheet(name, tri, rgb, views, filter_fn, extra_panels=None):
    sheet = Image.new('RGB', (1200, 1260), '#1f2630')
    for i, (label, eye, center, span, cut) in enumerate(views):
        if extra_panels and i in extra_panels:
            t_sub, c_sub = extra_panels[i]
            image = view(t_sub, c_sub, eye, center, span, (1200, 1200), cut)
        else:
            keep = filter_fn(i)
            image = view(tri[keep], rgb[keep], eye, center, span, (1200, 1200), cut)
        image.save(OUT / f'{name}-{label}.png')
        x, y = (i % 2) * 600, (i // 2) * 630
        sheet.paste(image.resize((600, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text(
            (x + 16, y + 604),
            f'0{i + 1}  /  {name.upper()}  /  {label.upper()}',
            fill='#ebe6da',
            font_size=15,
        )
    out_png = OUT / f'{name}.png'
    sheet.save(out_png)
    print(f'Wrote {out_png}')


def _exploded_nordic_log_triangles():
    """Export and reload exploded Finnish Petajavesi 4-course saddle-notched hand-hewn pine logs & birch dowels."""
    jpath = OUT / 'petajavesi_church_joinery.glb'

    def _joint_builder():
        for role, m in peta.nordic_double_notch_log_joint():
            mm = m.copy()
            if role == 'log_z0':
                mm.apply_translation([0.0, 0.28, 0.0])
            elif role == 'log_x1':
                mm.apply_translation([0.0, 0.62, 0.0])
            elif role == 'log_z1':
                mm.apply_translation([0.0, 0.96, 0.0])
            elif role == 'dowel':
                mm.apply_translation([0.0, 0.48 if mm.centroid[0] > 0.3 else 0.78, 0.0])
            yield role, mm

    export(jpath, _joint_builder)
    tri, rgb, _ = reload_glb(jpath)
    return tri, rgb


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    name = 'petajavesi_church'
    path = OUT / f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path, peta.members)
    tri, rgb, roles = reload_glb(path)
    j_tri, j_rgb = _exploded_nordic_log_triangles()

    views = [
        ('exterior', [-0.72, 0.30, -0.85], [0.0, 7.6, -4.5], 38.0, None),
        ('interior', [-0.46, 0.34, -1.0], [0.0, 4.4, 0.5], 19.5, (2, -5.8)),
        ('section', [-1.0, 0.0, 0.0], [0.0, 8.6, -4.5], 36.0, (0, 0.0)),
        ('joinery', [0.76, 0.36, 0.72], [0.35, 0.92, 0.35], 3.4, None),
    ]

    def filters(i):
        if i == 1:
            # Cutaway straight into the cruciform hand-hewn pine sanctuary showing the painted
            # red-ochre octagonal crossing dome-vault, carved corner pulpit, altar & log pews!
            cent = tri.mean(1)
            return (
                (cent[:, 2] > -5.8)
                & (cent[:, 1] < 9.5)
                & ~np.isin(roles, ['shingle', 'shingleDark', 'ground', 'lake'])
            )
        return np.ones(len(tri), bool)

    render_sheet(name, tri, rgb, views, filters, extra_panels={3: (j_tri, j_rgb)})


if __name__ == '__main__':
    main()
