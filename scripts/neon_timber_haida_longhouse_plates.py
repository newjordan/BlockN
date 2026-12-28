"""Export GLB & reloaded-GLB 4-panel architectural plate sheet for Haida Red-Cedar Longhouse.

Run: python -m scripts.neon_timber_haida_longhouse_plates [--reload]
"""
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from core.architecture import neon_timber_haida_longhouse as haida
from .castle_plates import view

OUT = Path('build/neon-showcase/world-timber')

COLORS = dict(
    water='396378',
    shore='9c978d',
    ground='586b47',
    ember='db5624',
    housePost='8f5f3c',
    ridgeBeam='9e6b44',
    plate='7a4e2f',
    wallPlank='a67a54',
    wallPlankAlt='946b48',
    pitPlank='785234',
    board='b58a60',
    boardAlt='a17952',
    roofPlank='7d6e61',
    roofDark='695b50',
    stormPole='63432c',
    totem='9e8168',
    canoe='7d4528',
    formBlack='232224',
    formRed='b02e23',
    formTeal='2b787a',
)


def export(path, builder):
    scene = trimesh.Scene()
    materials, instances = {}, {}
    for i, (role, mesh) in enumerate(builder()):
        color = COLORS.get(role, '8f653e')
        if role in ('roofPlank', 'roofDark', 'wallPlank', 'wallPlankAlt'):
            shift = (i * 11 % 11) - 5
            color = bytes(max(0, min(255, c + shift)) for c in bytes.fromhex(color)).hex()
        if color not in materials:
            materials[color] = trimesh.visual.material.PBRMaterial(
                baseColorFactor=list(bytes.fromhex(color + 'ff')),
                metallicFactor=0.0,
                roughnessFactor=0.45 if role == 'water' else 0.86,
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


def _exploded_cradle_triangles():
    """Export and reload exploded Haida red-cedar beam-cradle post + colossal purlin + slotted wall plate."""
    jpath = OUT / 'haida_longhouse_joinery.glb'

    def _joint_builder():
        for role, m in haida.haida_beam_cradle_joint():
            mm = m.copy()
            if role == 'ridgeBeam':
                mm.apply_translation([0.0, 0.65, 0.0])
            elif role == 'plate':
                mm.apply_translation([0.0, 0.0, -0.45])
            elif role in ('wallPlank', 'wallPlankAlt'):
                mm.apply_translation([0.0, -0.48, -0.45])
            elif role == 'formRed':
                mm.apply_translation([0.0, 0.0, -0.22])
            yield role, mm

    export(jpath, _joint_builder)
    tri, rgb, _ = reload_glb(jpath)
    return tri, rgb


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    name = 'haida_longhouse'
    path = OUT / f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path, haida.members)
    tri, rgb, roles = reload_glb(path)
    j_tri, j_rgb = _exploded_cradle_triangles()

    views = [
        ('exterior', [-0.62, 0.32, -1.0], [0.0, 5.2, -3.5], 34.0, None),
        ('interior', [-0.46, 0.30, -1.0], [0.0, 2.5, 0.5], 21.5, (2, -6.5)),
        ('section', [-1.0, 0.0, 0.0], [0.0, 5.8, -2.0], 29.0, (0, 0.0)),
        ('joinery', [0.72, 0.36, -0.92], [0.0, 0.65, -0.25], 5.4, None),
    ]

    def filters(i):
        if i == 1:
            # Cutaway revealing the sunken dax'a house-pit, central hearth, 12 carved house-posts & 6 colossal 19m cedar beams!
            cent = tri.mean(1)
            return (
                (np.abs(cent[:, 0]) < 8.4)
                & (cent[:, 2] > -8.2)
                & (cent[:, 2] < 9.2)
                & ~np.isin(roles, ['roofPlank', 'roofDark', 'stormPole', 'water', 'ground', 'totem', 'canoe', 'formBlack', 'formTeal'])
            )
        return np.ones(len(tri), bool)

    render_sheet(name, tri, rgb, views, filters, extra_panels={3: (j_tri, j_rgb)})


if __name__ == '__main__':
    main()
