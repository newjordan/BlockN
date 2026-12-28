"""Export GLB & reloaded-GLB 4-panel architectural plate sheet for Sulawesi Royal Tongkonan.

Run: python -m scripts.neon_timber_tongkonan_toraja_plates [--reload]
"""
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from core.architecture import neon_timber_tongkonan_toraja as toraja
from .castle_plates import view

OUT = Path('build/neon-showcase/world-timber')

COLORS = dict(
    ground='697554',
    stone='7d7a73',
    stoneLight='9e9a90',
    pile='6e472a',
    palm='9c7651',
    roroanX='995f34',
    roroanZ='b5743f',
    pato='7d4f2c',
    board='b58756',
    mast='734626',
    rafter='8c5d37',
    bambu='5c544b',
    bambuDark='47413a',
    thatch='6e655a',
    ridge='38332e',
    ebony='292524',
    red='ad2d24',
    gold='e8ae38',
    white='ece5d5',
)


def export(path, builder):
    scene = trimesh.Scene()
    materials, instances = {}, {}
    for i, (role, mesh) in enumerate(builder()):
        color = COLORS.get(role, '8f653e')
        if role in ('bambu', 'bambuDark', 'thatch', 'stone'):
            shift = (i * 11 % 11) - 5
            color = bytes(max(0, min(255, c + shift)) for c in bytes.fromhex(color)).hex()
        if color not in materials:
            materials[color] = trimesh.visual.material.PBRMaterial(
                baseColorFactor=list(bytes.fromhex(color + 'ff')),
                metallicFactor=0.06 if role == 'gold' else 0.0,
                roughnessFactor=0.86,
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


def _exploded_pile_joint_triangles():
    """Export and reload exploded Austronesian pierced ironwood pile + orthogonal roroan ties + pato."""
    jpath = OUT / 'tongkonan_toraja_joinery.glb'

    def _joint_builder():
        g_idx = 0
        for role, m in toraja.austronesian_pierced_pile_joint():
            mm = m.copy()
            if role == 'roroanX':
                mm.apply_translation([0.75, 0.0, 0.0])
            elif role == 'roroanZ':
                mm.apply_translation([0.0, 0.0, -0.75])
            elif role == 'pato':
                mm.apply_translation([0.0, 0.56, 0.0])
            elif role == 'gold':
                if g_idx == 0:
                    mm.apply_translation([0.75, 0.28, 0.0])
                else:
                    mm.apply_translation([0.0, 0.28, -0.75])
                g_idx += 1
            yield role, mm

    export(jpath, _joint_builder)
    tri, rgb, _ = reload_glb(jpath)
    return tri, rgb


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    name = 'tongkonan_toraja'
    path = OUT / f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path, toraja.members)
    tri, rgb, roles = reload_glb(path)
    j_tri, j_rgb = _exploded_pile_joint_triangles()

    views = [
        ('exterior', [-0.72, 0.34, -1.0], [0.8, 7.2, 0.0], 34.0, None),
        ('interior', [-0.62, 0.30, -1.0], [-3.8, 3.4, 0.0], 13.8, (2, -5.0)),
        ('section', [-1.0, 0.0, 0.0], [-3.8, 8.0, 0.0], 26.5, (0, -3.8)),
        ('joinery', [0.74, 0.42, -0.86], [0.15, 0.72, -0.15], 4.2, None),
    ]

    def filters(i):
        if i == 1:
            # Cutaway showing the Royal Tongkonan's pierced pile-and-tie substructure, polychrome chamber & hearth
            cent = tri.mean(1)
            is_upper_gable = (cent[:, 1] > 5.65) & np.isin(roles, ['red', 'gold', 'ebony', 'white'])
            return (
                (cent[:, 0] < 1.2)
                & (cent[:, 1] < 8.4)
                & ~is_upper_gable
                & ~np.isin(roles, ['bambu', 'bambuDark', 'thatch', 'ridge', 'rafter', 'ground', 'mast'])
            )
        if i == 2:
            # Longitudinal section straight through the Royal Tongkonan spine (x = -3.8)
            cent = tri.mean(1)
            return cent[:, 0] < 1.5
        return np.ones(len(tri), bool)

    render_sheet(name, tri, rgb, views, filters, extra_panels={3: (j_tri, j_rgb)})


if __name__ == '__main__':
    main()
