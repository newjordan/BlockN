"""Export GLB & reloaded-GLB 4-panel architectural plate sheet for Finland Kerimaki Cathedral.

Run: python -m scripts.neon_timber_kerimaki_cathedral_plates [--reload]
"""
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from core.architecture import neon_timber_kerimaki_cathedral as keri
from .castle_plates import view

OUT = Path('build/neon-showcase/world-timber')

COLORS = dict(
    meadow='637850',
    granite='8d8a84',
    graniteLight='aba79f',
    wallYellow='d9b56a',
    wallOchre='c7a258',
    white='f2eee4',
    glass='4e7491',
    pineDark='6e482b',
    column='c7975c',
    board='cfa26b',
    pew='9c6e42',
    tie='a37242',
    oculus='875830',
    domeRib='b07a45',
    lanternPost='e8e2d5',
    peg='f0be46',
    slate='4f5761',
    slateDark='3e454d',
    gold='f0c03e',
)


def export(path, builder):
    scene = trimesh.Scene()
    materials, instances = {}, {}
    for i, (role, mesh) in enumerate(builder()):
        color = COLORS.get(role, '8f653e')
        if role in ('slate', 'slateDark', 'wallYellow', 'wallOchre'):
            shift = (i * 11 % 11) - 5
            color = bytes(max(0, min(255, c + shift)) for c in bytes.fromhex(color)).hex()
        if color not in materials:
            materials[color] = trimesh.visual.material.PBRMaterial(
                baseColorFactor=list(bytes.fromhex(color + 'ff')),
                metallicFactor=0.26 if role == 'gold' else 0.0,
                roughnessFactor=0.52 if role in ('gold', 'glass', 'slate') else 0.85,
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


def _exploded_oculus_triangles():
    """Export and reload exploded Finnish pine dome compression oculus ring + radial ribs + lantern posts."""
    jpath = OUT / 'kerimaki_cathedral_joinery.glb'

    def _joint_builder():
        r_idx = 0
        for role, m in keri.nordic_dome_oculus_joint():
            mm = m.copy()
            if role == 'domeRib':
                dx = -0.58 if r_idx == 0 else 0.58
                r_idx += 1
                mm.apply_translation([dx, -0.15, 0.0])
            elif role == 'lanternPost':
                mm.apply_translation([0.0, 0.48, 0.0])
            elif role == 'tie':
                mm.apply_translation([0.0, -0.45, 0.0])
            elif role == 'peg':
                mm.apply_translation([0.0, 0.0, -0.55])
            yield role, mm

    export(jpath, _joint_builder)
    tri, rgb, _ = reload_glb(jpath)
    return tri, rgb


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    name = 'kerimaki_cathedral'
    path = OUT / f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path, keri.members)
    tri, rgb, roles = reload_glb(path)
    j_tri, j_rgb = _exploded_oculus_triangles()

    views = [
        ('exterior', [-0.66, 0.34, -1.0], [0.0, 17.5, 0.0], 56.0, None),
        ('interior', [-0.46, 0.24, -1.0], [0.0, 15.8, 2.0], 29.0, (2, -8.0)),
        ('section', [-1.0, 0.0, 0.0], [0.0, 18.2, 0.0], 50.0, (0, 0.0)),
        ('joinery', [0.56, 0.38, -1.0], [0.0, 0.10, 0.0], 6.4, None),
    ]

    def filters(i):
        if i == 1:
            # Luminous interior cutaway revealing the 24 turned pine columns, double-tier galleries,
            # 5,000-seat pews, white-and-gold altar, and 16 curved laminated pine dome ribs converging on the oculus!
            return ~np.isin(roles, ['slate', 'slateDark', 'wallYellow', 'wallOchre', 'meadow'])
        return np.ones(len(tri), bool)

    render_sheet(name, tri, rgb, views, filters, extra_panels={3: (j_tri, j_rgb)})


if __name__ == '__main__':
    main()
