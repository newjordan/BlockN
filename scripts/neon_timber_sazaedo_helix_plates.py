"""Export GLB & reloaded-GLB 4-panel architectural plate sheet for Aizu Sazaedo Double-Helix Tower.

Run: python -m scripts.neon_timber_sazaedo_helix_plates [--reload]
"""
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from core.architecture import neon_timber_sazaedo_helix as sazaedo
from .castle_plates import view

OUT = Path('build/neon-showcase/world-timber')

COLORS = dict(
    gravel='c9c3b6',
    stone='8f8a80',
    stoneLight='a8a398',
    stoneCap='bfbab0',
    corePost='7a4a28',
    outerPost='8c5934',
    beam='734525',
    cantilever='9e6436',
    stringer='85522b',
    rampUp='d49a57',
    rampDown='a86d3b',
    railUp='e3b06b',
    railDown='8f582c',
    cleat='6e4222',
    bridge='c7502c',
    niche='5c331e',
    pin='f0be46',
    wall='7d5638',
    plaster='ede6d6',
    window='3d5469',
    rafter='916139',
    kawara='424c54',
    kawaraDark='333b42',
    roll='56626b',
    ridge='2a3138',
    gold='f0c243',
)


def export(path, builder):
    scene = trimesh.Scene()
    materials, instances = {}, {}
    for i, (role, mesh) in enumerate(builder()):
        color = COLORS.get(role, '8f653e')
        if role in ('kawara', 'kawaraDark', 'stone', 'rampUp', 'rampDown'):
            shift = (i * 11 % 11) - 5
            color = bytes(max(0, min(255, c + shift)) for c in bytes.fromhex(color)).hex()
        if color not in materials:
            materials[color] = trimesh.visual.material.PBRMaterial(
                baseColorFactor=list(bytes.fromhex(color + 'ff')),
                metallicFactor=0.22 if role == 'gold' else 0.0,
                roughnessFactor=0.58 if role in ('kawara', 'roll', 'gold') else 0.85,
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


def _exploded_helix_joint_triangles():
    """Export and reload exploded double-helix radial ramp cantilever + core mast + stringer joint."""
    jpath = OUT / 'sazaedo_helix_joinery.glb'

    def _joint_builder():
        for role, m in sazaedo.helix_cantilever_joint():
            mm = m.copy()
            if role == 'cantilever':
                mm.apply_translation([0.55, 0.0, 0.0])
            elif role == 'stringer':
                mm.apply_translation([0.55, 0.34, 0.0])
            elif role in ('rampUp', 'cleat'):
                mm.apply_translation([0.55, 0.72, 0.0])
            elif role == 'pin':
                mm.apply_translation([0.0, 0.0, -0.52])
            yield role, mm

    export(jpath, _joint_builder)
    tri, rgb, _ = reload_glb(jpath)
    return tri, rgb


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    name = 'sazaedo_helix'
    path = OUT / f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path, sazaedo.members)
    tri, rgb, roles = reload_glb(path)
    j_tri, j_rgb = _exploded_helix_joint_triangles()

    views = [
        ('exterior', [-0.66, 0.36, -1.0], [0.0, 8.6, -0.6], 23.0, None),
        ('interior', [-0.68, 0.32, -1.0], [0.0, 5.8, 0.0], 13.8, None),
        ('section', [-1.0, 0.0, 0.0], [0.0, 9.2, -0.5], 21.5, (0, 0.0)),
        ('joinery', [0.68, 0.38, -0.92], [1.1, 0.55, 0.0], 4.2, None),
    ]

    def filters(i):
        if i == 1:
            # Pure DNA-like double-helix spiral ramp sculpture inside the 6 cedar core masts + Taiko summit bridge!
            cent = tri.mean(1)
            return (
                (cent[:, 1] >= sazaedo.PODIUM_Y - 0.15)
                & (cent[:, 1] < 12.2)
                & ~np.isin(roles, ['kawara', 'kawaraDark', 'roll', 'ridge', 'rafter', 'wall', 'plaster', 'window', 'gravel', 'outerPost', 'beam'])
            )
        return np.ones(len(tri), bool)

    render_sheet(name, tri, rgb, views, filters, extra_panels={3: (j_tri, j_rgb)})


if __name__ == '__main__':
    main()
