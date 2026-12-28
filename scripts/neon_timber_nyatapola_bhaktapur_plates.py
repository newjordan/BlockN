"""Export GLB & reloaded-GLB 4-panel architectural plate sheet for Bhaktapur Nyatapola Pagoda.

Run: python -m scripts.neon_timber_nyatapola_bhaktapur_plates [--reload]
"""
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from core.architecture import neon_timber_nyatapola_bhaktapur as nya
from .castle_plates import view

OUT = Path('build/neon-showcase/world-timber')

COLORS = dict(
    plaza='c2b8a6',
    stone='948e84',
    stoneLight='b3ada2',
    brick='9e4733',
    brickDark='853a29',
    guardianStone='b8b0a0',
    guardianGrey='807c75',
    guardianOchre='c78f48',
    guardianGold='d9a73d',
    nidal='5c3923',
    dhalin='754b2e',
    tundal='8a5734',
    purlin='6e4429',
    rafter='99643d',
    board='ad7b4e',
    tile='8f422e',
    tileDark='753423',
    ridge='5c271a',
    gold='f0c03e',
)


def export(path, builder):
    scene = trimesh.Scene()
    materials, instances = {}, {}
    for i, (role, mesh) in enumerate(builder()):
        color = COLORS.get(role, '8f653e')
        if role in ('tile', 'tileDark', 'brick', 'brickDark'):
            shift = (i * 11 % 11) - 5
            color = bytes(max(0, min(255, c + shift)) for c in bytes.fromhex(color)).hex()
        if color not in materials:
            materials[color] = trimesh.visual.material.PBRMaterial(
                baseColorFactor=list(bytes.fromhex(color + 'ff')),
                metallicFactor=0.28 if role == 'gold' else 0.0,
                roughnessFactor=0.48 if role == 'gold' else 0.85,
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


def _exploded_tundal_triangles():
    """Export and reload exploded Newari seismic nidal + dhalin + 45-deg tundal strut + purlin."""
    jpath = OUT / 'nyatapola_bhaktapur_joinery.glb'

    def _joint_builder():
        for role, m in nya.newari_tundal_strut_joint():
            mm = m.copy()
            if role == 'dhalin':
                mm.apply_translation([0.0, 0.34, -0.35])
            elif role == 'tundal':
                mm.apply_translation([0.0, 0.0, 0.42])
            elif role == 'purlin':
                mm.apply_translation([0.0, 0.28, 0.56])
            elif role == 'rafter':
                mm.apply_translation([0.0, 0.65, 0.56])
            elif role == 'gold':
                mm.apply_translation([0.0, 0.65, -0.35])
            yield role, mm

    export(jpath, _joint_builder)
    tri, rgb, _ = reload_glb(jpath)
    return tri, rgb


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    name = 'nyatapola_bhaktapur'
    path = OUT / f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path, nya.members)
    tri, rgb, roles = reload_glb(path)
    j_tri, j_rgb = _exploded_tundal_triangles()

    views = [
        ('exterior', [-0.62, 0.32, -1.0], [0.0, 15.2, 0.0], 39.0, None),
        ('interior', [-0.52, 0.30, -1.0], [0.0, 17.5, 0.0], 17.5, (2, -3.5)),
        ('section', [-1.0, 0.0, 0.0], [0.0, 16.0, 0.0], 38.0, (0, 0.0)),
        ('joinery', [0.85, 0.36, 0.65], [0.0, 1.25, 0.55], 4.8, None),
    ]

    def filters(i):
        if i == 1:
            # Cutaway revealing the Newari dalan colonnade, Siddhi Lakshmi shrine, seismic timber rings & 5-tier tundal struts!
            cent = tri.mean(1)
            return (
                (cent[:, 1] >= nya.PLINTH_TOP - 0.35)
                & (cent[:, 1] < 29.0)
                & ~np.isin(roles, ['tile', 'tileDark', 'ridge', 'plaza', 'brick', 'brickDark'])
            )
        return np.ones(len(tri), bool)

    render_sheet(name, tri, rgb, views, filters, extra_panels={3: (j_tri, j_rgb)})


if __name__ == '__main__':
    main()
