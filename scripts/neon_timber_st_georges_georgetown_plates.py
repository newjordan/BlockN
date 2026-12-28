"""Export GLB & reloaded-GLB 4-panel architectural plate sheet for Guyana St. George's Greenheart Cathedral.

Run: python -m scripts.neon_timber_st_georges_georgetown_plates [--reload]
"""
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from core.architecture import neon_timber_st_georges_georgetown as george
from .castle_plates import view

OUT = Path('build/neon-showcase/world-timber')

COLORS = dict(
    ground='587d46',
    plinth='7a7873',
    plinthLight='9e9c95',
    ivory='f2eee6',
    towerIvory='f2eee6',
    ivoryDark='d9d3c7',
    slate='4d5c6e',
    slateDark='384554',
    pier='634329',
    capital='785233',
    arch_l='8a5f3b',
    arch_r='996b45',
    king_post='734e30',
    tie='6e4a2d',
    crabwood='96663d',
    bolt='2b2e33',
    glassBlue='356b96',
    glassRed='a82e2b',
    gold='f0c03e',
)


def export(path, builder):
    scene = trimesh.Scene()
    materials, instances = {}, {}
    for i, (role, mesh) in enumerate(builder()):
        color = COLORS.get(role, 'f2eee6')
        if role in ('slate', 'slateDark', 'ivory', 'crabwood'):
            shift = (i * 11 % 11) - 5
            color = bytes(max(0, min(255, c + shift)) for c in bytes.fromhex(color)).hex()
        if color not in materials:
            materials[color] = trimesh.visual.material.PBRMaterial(
                baseColorFactor=list(bytes.fromhex(color + 'ff')),
                metallicFactor=0.50 if role in ('gold', 'bolt') else 0.0,
                roughnessFactor=0.35 if role in ('gold', 'glassBlue', 'glassRed') else 0.80,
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


def _exploded_greenheart_triangles():
    """Export and reload exploded Demerara Greenheart bundled pier + capital + Gothic arches + king-strut + tie."""
    jpath = OUT / 'st_georges_georgetown_joinery.glb'

    def _joint_builder():
        for role, m in george.greenheart_hurricane_brace_joint():
            mm = m.copy()
            if role == 'capital':
                mm.apply_translation([0.0, 0.36, 0.0])
            elif role == 'arch_l':
                mm.apply_translation([-0.38, 0.72, 0.0])
            elif role == 'arch_r':
                mm.apply_translation([0.38, 0.72, 0.0])
            elif role == 'king_post':
                mm.apply_translation([0.0, 0.78, 0.0])
            elif role == 'bolt':
                mm.apply_translation([0.0, 0.78, 0.56])
            elif role == 'tie':
                mm.apply_translation([0.0, 1.18, 0.0])
            yield role, mm

    export(jpath, _joint_builder)
    tri, rgb, _ = reload_glb(jpath)
    return tri, rgb


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    name = 'st_georges_georgetown'
    path = OUT / f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path, george.members)
    tri, rgb, roles = reload_glb(path)
    j_tri, j_rgb = _exploded_greenheart_triangles()

    views = [
        ('exterior', [-0.62, 0.26, -1.0], [0.0, 20.0, -1.0], 56.0, None),
        ('interior', [-0.34, 0.28, -1.0], [0.0, 8.2, 1.5], 24.0, (2, -11.5)),
        ('section', [-1.0, 0.0, 0.0], [0.0, 21.5, -1.0], 50.0, (0, 0.0)),
        ('joinery', [0.58, 0.24, 0.88], [0.0, 2.35, 0.05], 5.6, None),
    ]

    def filters(i):
        if i == 1:
            # Cutaway straight down the soaring Demerara Greenheart Gothic nave: bundled piers,
            # pointed timber arcades, open scissor roof trusses, pews & crimson sanctuary lancet!
            cent = tri.mean(1)
            return (
                (cent[:, 2] > -11.5)
                & (cent[:, 1] < 17.8)
                & ~np.isin(roles, ['slate', 'slateDark', 'towerIvory', 'ground'])
            )
        return np.ones(len(tri), bool)

    render_sheet(name, tri, rgb, views, filters, extra_panels={3: (j_tri, j_rgb)})


if __name__ == '__main__':
    main()
