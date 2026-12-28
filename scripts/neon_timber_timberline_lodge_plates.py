"""Export GLB & reloaded-GLB 4-panel architectural plate sheet for Oregon Mount Hood Timberline Lodge.

Run: python -m scripts.neon_timber_timberline_lodge_plates [--reload]
"""
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from core.architecture import neon_timber_timberline_lodge as lodge
from .castle_plates import view

OUT = Path('build/neon-showcase/world-timber')

COLORS = dict(
    snow='eceff2',
    basalt='5c5a57',
    basaltLight='787570',
    basaltDark='403e3c',
    column='785233',
    girder='8c613d',
    knee_brace='69462a',
    cedar='825b3b',
    dormerCedar='825b3b',
    dormerGlass='4e7087',
    pineFloor='ab8054',
    pineLight='bd9366',
    pineDark='4a321e',
    iron_strap='292a2e',
    bolt='40434a',
    glass='4e7087',
    ember='e86424',
    shake='594a3e',
    shakeDark='40352c',
)


def export(path, builder):
    scene = trimesh.Scene()
    materials, instances = {}, {}
    for i, (role, mesh) in enumerate(builder()):
        color = COLORS.get(role, '785233')
        if role in ('shake', 'shakeDark', 'basalt', 'basaltLight', 'cedar'):
            shift = (i * 11 % 11) - 5
            color = bytes(max(0, min(255, c + shift)) for c in bytes.fromhex(color)).hex()
        if color not in materials:
            materials[color] = trimesh.visual.material.PBRMaterial(
                baseColorFactor=list(bytes.fromhex(color + 'ff')),
                metallicFactor=0.55 if role in ('iron_strap', 'bolt') else 0.0,
                roughnessFactor=0.38 if role in ('glass', 'iron_strap', 'bolt') else 0.86,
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


def _exploded_cascadian_triangles():
    """Export and reload exploded Cascadian Ponderosa pine column + Douglas-fir girder + knee-brace + forged iron strap."""
    jpath = OUT / 'timberline_lodge_joinery.glb'

    def _joint_builder():
        for role, m in lodge.cascadian_log_iron_strap_joint():
            mm = m.copy()
            if role == 'girder':
                mm.apply_translation([0.42, 0.0, 0.0])
            elif role == 'knee_brace':
                mm.apply_translation([0.42, -0.35, 0.0])
            elif role == 'iron_strap':
                mm.apply_translation([0.0, 0.0, 0.42 if mm.centroid[2] > 0 else -0.42])
            elif role == 'bolt':
                mm.apply_translation([0.0, 0.0, 0.85])
            yield role, mm

    export(jpath, _joint_builder)
    tri, rgb, _ = reload_glb(jpath)
    return tri, rgb


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    name = 'timberline_lodge'
    path = OUT / f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path, lodge.members)
    tri, rgb, roles = reload_glb(path)
    j_tri, j_rgb = _exploded_cascadian_triangles()

    views = [
        ('exterior', [-0.46, 0.30, -1.0], [0.0, 9.8, 0.0], 54.0, None),
        ('interior', [-0.48, 0.32, -1.0], [0.0, 7.6, 0.5], 22.0, (2, -7.8)),
        ('section', [0.0, 0.0, -1.0], [0.0, 11.2, 0.0], 50.0, (2, 0.0)),
        ('joinery', [0.58, 0.26, 0.88], [0.52, 1.35, 0.12], 4.4, None),
    ]

    def filters(i):
        if i == 1:
            # Cutaway straight into the soaring hexagonal Ponderosa-pine atrium: colossal 23m central
            # volcanic-stone 6-hearth chimney with glowing fireboxes, 6 giant pine columns & mezzanine!
            cent = tri.mean(1)
            return (
                (np.hypot(cent[:, 0], cent[:, 2]) < 9.85)
                & (cent[:, 2] > -7.8)
                & (cent[:, 1] < 19.5)
                & ~np.isin(roles, ['shake', 'shakeDark', 'dormerCedar', 'dormerGlass', 'snow'])
            )
        return np.ones(len(tri), bool)

    render_sheet(name, tri, rgb, views, filters, extra_panels={3: (j_tri, j_rgb)})


if __name__ == '__main__':
    main()
