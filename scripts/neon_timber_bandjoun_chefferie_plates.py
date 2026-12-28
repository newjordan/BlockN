"""Export GLB & reloaded-GLB 4-panel architectural plate sheet for Bandjoun Royal Chefferie Great Hall.

Run: python -m scripts.neon_timber_bandjoun_chefferie_plates [--reload]
"""
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from core.architecture import neon_timber_bandjoun_chefferie as bandjoun
from .castle_plates import view

OUT = Path('build/neon-showcase/world-timber')

COLORS = dict(
    ground='9c704c',
    basalt='4a4745',
    basaltLight='696460',
    iroko='5c3822',
    irokoDark='3b2214',
    lintel='6b4228',
    bamboo_x='c7a265',
    bamboo_z='ad884e',
    rafter='b89054',
    peg='452818',
    crimson='9e2b20',
    ochre='d69e3a',
    thatch='8a7352',
    thatchDark='705c3f',
)


def export(path, builder):
    scene = trimesh.Scene()
    materials, instances = {}, {}
    for i, (role, mesh) in enumerate(builder()):
        color = COLORS.get(role, '8a7352')
        if role in ('thatch', 'thatchDark', 'bamboo_x', 'bamboo_z', 'basalt'):
            shift = (i * 11 % 13) - 6
            color = bytes(max(0, min(255, c + shift)) for c in bytes.fromhex(color)).hex()
        if color not in materials:
            materials[color] = trimesh.visual.material.PBRMaterial(
                baseColorFactor=list(bytes.fromhex(color + 'ff')),
                metallicFactor=0.0,
                roughnessFactor=0.88 if role in ('thatch', 'thatchDark', 'ground') else 0.76,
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


def _exploded_bamileke_triangles():
    """Export and reload exploded Bamileke caryatid column + notched lintel + bamboo lattice + rafter + peg."""
    jpath = OUT / 'bandjoun_chefferie_joinery.glb'

    def _joint_builder():
        for role, m in bandjoun.bamileke_bamboo_column_joint():
            mm = m.copy()
            if role == 'lintel':
                mm.apply_translation([0.0, 0.42, 0.0])
            elif role == 'bamboo_x':
                mm.apply_translation([0.0, 0.0, -0.35])
            elif role == 'bamboo_z':
                mm.apply_translation([0.0, 0.0, -0.70])
            elif role == 'rafter':
                mm.apply_translation([0.0, 0.85, 0.14])
            elif role == 'peg':
                mm.apply_translation([0.0, 1.32, 0.0])
            yield role, mm

    export(jpath, _joint_builder)
    tri, rgb, _ = reload_glb(jpath)
    return tri, rgb


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    name = 'bandjoun_chefferie'
    path = OUT / f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path, bandjoun.members)
    tri, rgb, roles = reload_glb(path)
    j_tri, j_rgb = _exploded_bamileke_triangles()

    views = [
        ('exterior', [-0.62, 0.30, -1.0], [0.0, 8.8, 0.0], 30.0, None),
        ('interior', [-0.48, 0.30, -1.0], [0.0, 5.8, 0.8], 16.5, (2, -4.1)),
        ('section', [-1.0, 0.0, 0.0], [0.0, 9.2, 0.0], 27.0, (0, 0.0)),
        ('joinery', [0.80, 0.34, 0.72], [0.0, 1.78, -0.05], 4.8, None),
    ]

    def filters(i):
        if i == 1:
            # Cutaway straight into the woven bamboo sanctuary, 4 central king-posts,
            # soaring conical bamboo rib-and-ring cupola & royal throne dais!
            cent = tri.mean(1)
            return (
                (cent[:, 1] < 13.5)
                & (cent[:, 2] > -4.2)
                & ~np.isin(roles, ['thatch', 'thatchDark', 'ground'])
            )
        return np.ones(len(tri), bool)

    render_sheet(name, tri, rgb, views, filters, extra_panels={3: (j_tri, j_rgb)})


if __name__ == '__main__':
    main()
