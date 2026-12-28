"""Export GLB & reloaded-GLB 4-panel architectural plate sheet for Strasbourg Maison Kammerzell Guildhouse.

Run: python -m scripts.neon_timber_kammerzell_guildhouse_plates [--reload]
"""
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from core.architecture import neon_timber_kammerzell_guildhouse as kammerzell
from .castle_plates import view

OUT = Path('build/neon-showcase/world-timber')

COLORS = dict(
    ground='7d7a74',
    sandstone='bf8473',
    sandstoneDark='9c6354',
    plaster='ede0c5',
    oakDark='362317',
    post='472f1e',
    plate='573a25',
    corbel='3b2618',
    joist='6e4a30',
    bressummer='402a1a',
    upper_post='3d2718',
    brace='523622',
    glass='4e7087',
    copper='569682',
    copperDark='3d7362',
    tile='a84a2d',
    tileDark='85361e',
    gold='e8b838',
)


def export(path, builder):
    scene = trimesh.Scene()
    materials, instances = {}, {}
    for i, (role, mesh) in enumerate(builder()):
        color = COLORS.get(role, '6e4a30')
        if role in ('tile', 'tileDark', 'sandstone', 'plaster', 'copper'):
            shift = (i * 11 % 11) - 5
            color = bytes(max(0, min(255, c + shift)) for c in bytes.fromhex(color)).hex()
        if color not in materials:
            materials[color] = trimesh.visual.material.PBRMaterial(
                baseColorFactor=list(bytes.fromhex(color + 'ff')),
                metallicFactor=0.40 if role in ('gold', 'copper', 'copperDark') else 0.0,
                roughnessFactor=0.38 if role in ('gold', 'glass', 'copper') else 0.80,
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


def _exploded_jetty_triangles():
    """Export and reload exploded Alsatian Renaissance corner jetty post + plate + corbel + joist + bressummer."""
    jpath = OUT / 'kammerzell_guildhouse_joinery.glb'

    def _joint_builder():
        for role, m in kammerzell.alsatian_jetty_dragon_beam_joint():
            mm = m.copy()
            if role == 'plate':
                mm.apply_translation([0.0, 0.34, 0.0])
            elif role == 'corbel':
                mm.apply_translation([0.0, 0.0, -0.42])
            elif role == 'joist':
                mm.apply_translation([0.0, 0.72, 0.0])
            elif role == 'bressummer':
                mm.apply_translation([0.0, 1.12, -0.18])
            elif role == 'upper_post':
                mm.apply_translation([0.0, 1.54, -0.18])
            elif role == 'brace':
                mm.apply_translation([0.22, 1.62, -0.18])
            yield role, mm

    export(jpath, _joint_builder)
    tri, rgb, _ = reload_glb(jpath)
    return tri, rgb


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    name = 'kammerzell_guildhouse'
    path = OUT / f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path, kammerzell.members)
    tri, rgb, roles = reload_glb(path)
    j_tri, j_rgb = _exploded_jetty_triangles()

    views = [
        ('exterior', [-0.66, 0.24, -1.0], [-0.4, 12.2, -0.8], 34.0, None),
        ('interior', [-0.42, 0.24, -1.0], [0.0, 12.4, 1.0], 24.5, (2, -5.2)),
        ('section', [-1.0, 0.0, 0.0], [0.0, 12.6, -0.5], 32.0, (0, 0.0)),
        ('joinery', [-0.72, 0.26, -0.86], [0.10, 2.35, -0.35], 5.6, None),
    ]

    def filters(i):
        if i == 1:
            # Cutaway straight into the 5-story timber guild-hall floors, oak stanchions,
            # cantilevered floor joists & soaring 3-tier medieval queen-post attic loft!
            cent = tri.mean(1)
            return (
                (cent[:, 2] > -5.2)
                & ~np.isin(roles, ['tile', 'tileDark', 'copper', 'copperDark', 'ground'])
            )
        return np.ones(len(tri), bool)

    render_sheet(name, tri, rgb, views, filters, extra_panels={3: (j_tri, j_rgb)})


if __name__ == '__main__':
    main()
