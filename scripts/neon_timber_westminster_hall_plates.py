"""Export GLB & reloaded-GLB 4-panel architectural plate sheet for Westminster Hall.

Run: python -m scripts.neon_timber_westminster_hall_plates [--reload]
"""
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from core.architecture import neon_timber_westminster_hall as hall
from .castle_plates import view

OUT = Path('build/neon-showcase/world-timber')

COLORS = dict(
    ashlar='cfc4ad',
    ashlarLight='dfd5bf',
    buttress='beb29a',
    corbel='e3d9c3',
    mullion='b8ac94',
    paving='c8beaa',
    flag='b0a692',
    glass='4e7494',
    amber='c79748',
    hammer='87552d',
    hammerpost='945e33',
    wallpost='7a4b26',
    wallbrace='9c6739',
    greatarch='a86f3c',
    collar='8a572f',
    crownpost='966136',
    upperbrace='a36c3e',
    principal='784b26',
    tracery='b57f4b',
    purlin='7d4e29',
    windbrace='9e693a',
    common='a67444',
    angel='c99452',
    shield='9c2a24',
    gold='ebb83b',
    peg='e8be6b',
    lantern='6e4526',
    louvre='8c5d36',
    lead='54606e',
    leadLight='687584',
    slate='45505d',
    seam='7b8794',
)


def export(path, builder):
    scene = trimesh.Scene()
    materials, instances = {}, {}
    for i, (role, mesh) in enumerate(builder()):
        color = COLORS.get(role, '8f653e')
        if role in ('ashlar', 'lead', 'slate', 'paving', 'flag'):
            shift = (i * 13 % 11) - 5
            color = bytes(max(0, min(255, c + shift)) for c in bytes.fromhex(color)).hex()
        if color not in materials:
            materials[color] = trimesh.visual.material.PBRMaterial(
                baseColorFactor=list(bytes.fromhex(color + 'ff')),
                metallicFactor=0.12 if role in ('gold', 'lead', 'seam') else 0.0,
                roughnessFactor=0.65 if role in ('lead', 'seam', 'glass') else 0.85,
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


def _exploded_hammerbeam_triangles():
    """Export and reload exploded oak hammerbeam-to-hammerpost-to-arch-rib mortise & peg joint."""
    jpath = OUT / 'westminster_hall_joinery.glb'

    def _joint_builder():
        arch_idx = 0
        for role, m in hall.hammerbeam_junction():
            mm = m.copy()
            if role == 'hammer':
                pass
            elif role == 'hammerpost':
                mm.apply_translation([0.0, 0.82, 0.0])
            elif role == 'wallbrace':
                mm.apply_translation([0.38, -0.78, 0.0])
            elif role == 'greatarch':
                dz = -0.92 if arch_idx == 0 else 0.92
                arch_idx += 1
                mm.apply_translation([0.0, 0.14, dz])
            elif role == 'peg':
                mm.apply_translation([0.0, 0.0, -0.68])
            yield role, mm

    export(jpath, _joint_builder)
    tri, rgb, _ = reload_glb(jpath)
    return tri, rgb


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    name = 'westminster_hall'
    path = OUT / f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path, hall.members)
    tri, rgb, roles = reload_glb(path)
    j_tri, j_rgb = _exploded_hammerbeam_triangles()

    views = [
        ('exterior', [-0.72, 0.38, -1.0], [0.0, 13.5, -1.0], 70.0, None),
        ('interior', [-0.26, 0.14, -1.0], [0.0, 13.8, 4.0], 28.0, (2, -16.5)),
        ('section', [0.0, 0.0, -1.0], [0.0, 17.5, 0.0], 39.0, (2, -0.5)),
        ('joinery', [0.68, 0.42, -1.0], [6.55, 12.6, 0.0], 7.4, None),
    ]

    def filters(i):
        if i == 1:
            # Dramatic soaring interior looking straight down the hammerbeam nave toward the South 9-light window
            return ~np.isin(roles, ['lead', 'leadLight', 'slate', 'seam', 'common'])
        if i == 2:
            # Clean transverse cross-section right through the central truss & smoke-lantern flèche
            cent = tri.mean(1)
            return cent[:, 2] >= -1.2
        return np.ones(len(tri), bool)

    render_sheet(name, tri, rgb, views, filters, extra_panels={3: (j_tri, j_rgb)})


if __name__ == '__main__':
    main()
