"""Export GLB & reloaded-GLB 4-panel architectural plate sheet for Cressing Temple Knights Templar Wheat Barn.

Run: python -m scripts.neon_timber_cressing_wheatbarn_plates [--reload]
"""
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from core.architecture import neon_timber_cressing_wheatbarn as barn
from .castle_plates import view

OUT = Path('build/neon-showcase/world-timber')

COLORS = dict(
    ground='657d4e',
    flint='7d7a73',
    floor='7a644b',
    brick='9e4d3a',
    weatherboard='3b322b',
    weatherboardDark='2b241f',
    post='825a36',
    arcade_plate='946840',
    tie_beam='75502f',
    passing_brace='ab7a4b',
    oakLight='9e7045',
    peg='452c17',
    tile='9e472d',
    tileDark='823721',
    ridge='692917',
)


def export(path, builder):
    scene = trimesh.Scene()
    materials, instances = {}, {}
    for i, (role, mesh) in enumerate(builder()):
        color = COLORS.get(role, '825a36')
        if role in ('tile', 'tileDark', 'weatherboard', 'oakLight'):
            shift = (i * 11 % 11) - 5
            color = bytes(max(0, min(255, c + shift)) for c in bytes.fromhex(color)).hex()
        if color not in materials:
            materials[color] = trimesh.visual.material.PBRMaterial(
                baseColorFactor=list(bytes.fromhex(color + 'ff')),
                metallicFactor=0.0,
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


def _exploded_templar_triangles():
    """Export and reload exploded 13th-c. Cressing Temple jowled arcade post + plate + tie-beam + passing-brace."""
    jpath = OUT / 'cressing_wheatbarn_joinery.glb'

    def _joint_builder():
        for role, m in barn.templar_passing_brace_joint():
            mm = m.copy()
            if role == 'arcade_plate':
                mm.apply_translation([0.0, 0.40, 0.0])
            elif role == 'tie_beam':
                mm.apply_translation([0.0, 0.85, 0.0])
            elif role == 'passing_brace':
                mm.apply_translation([0.0, 0.25, -0.55])
            elif role == 'peg':
                mm.apply_translation([0.0, 0.25, -1.02])
            yield role, mm

    export(jpath, _joint_builder)
    tri, rgb, _ = reload_glb(jpath)
    return tri, rgb


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    name = 'cressing_wheatbarn'
    path = OUT / f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path, barn.members)
    tri, rgb, roles = reload_glb(path)
    j_tri, j_rgb = _exploded_templar_triangles()

    views = [
        ('exterior', [-0.75, 0.30, -0.82], [0.0, 6.2, 0.0], 44.0, None),
        ('interior', [-0.32, 0.24, -1.0], [0.0, 6.4, 3.0], 22.0, (2, -12.0)),
        ('section', [0.0, 0.0, -1.0], [0.0, 6.8, 0.0], 22.0, (2, -3.5)),
        ('joinery', [0.52, 0.26, -0.92], [0.0, 1.95, -0.22], 5.4, None),
    ]

    def filters(i):
        if i == 1:
            # Cutaway straight down the Cathedral of Oak nave: massive jowled arcade posts,
            # continuous 13th-century diagonal passing-braces, cambered tie-beams & crown-posts!
            cent = tri.mean(1)
            return (
                (cent[:, 2] > -12.0)
                & (cent[:, 2] < 18.2)
                & ~np.isin(roles, ['tile', 'tileDark', 'ridge', 'ground'])
            )
        return np.ones(len(tri), bool)

    render_sheet(name, tri, rgb, views, filters, extra_panels={3: (j_tri, j_rgb)})


if __name__ == '__main__':
    main()
