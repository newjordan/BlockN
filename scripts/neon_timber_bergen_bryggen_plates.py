"""Export GLB & reloaded-GLB 4-panel architectural plate sheet for Norway Bergen Bryggen Hanseatic Wharf.

Run: python -m scripts.neon_timber_bergen_bryggen_plates [--reload]
"""
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from core.architecture import neon_timber_bergen_bryggen as bryggen
from .castle_plates import view

OUT = Path('build/neon-showcase/world-timber')

COLORS = dict(
    fjord='32637d',
    stoneDark='5e5c57',
    post='6e4a2d',
    plate='805736',
    tie_beam='8f633e',
    hoist_beam='5c3c22',
    brace='754f30',
    pulley='c49547',
    timberFloor='9c7752',
    timberDark='3d291a',
    crimson='a62d24',
    ochre='c98932',
    mustard='d9ad3b',
    cream='ebe3d1',
    rustRed='8f3829',
    trimWhite='f5f2eb',
    glass='426680',
    tileRed='a8482c',
    tileRedDark='87361e',
    tileSlate='4d545c',
    tileSlateDark='383d42',
)


def export(path, builder):
    scene = trimesh.Scene()
    materials, instances = {}, {}
    for i, (role, mesh) in enumerate(builder()):
        color = COLORS.get(role, '805736')
        if role in ('tileRed', 'tileRedDark', 'tileSlate', 'tileSlateDark', 'timberFloor'):
            shift = (i * 11 % 11) - 5
            color = bytes(max(0, min(255, c + shift)) for c in bytes.fromhex(color)).hex()
        if color not in materials:
            materials[color] = trimesh.visual.material.PBRMaterial(
                baseColorFactor=list(bytes.fromhex(color + 'ff')),
                metallicFactor=0.0,
                roughnessFactor=0.35 if role in ('fjord', 'glass') else 0.84,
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


def _exploded_hanseatic_triangles():
    """Export and reload exploded Hanseatic Bryggen pine post + wall-plate + tie-beam + hoist crane + pulley."""
    jpath = OUT / 'bergen_bryggen_joinery.glb'

    def _joint_builder():
        for role, m in bryggen.hanseatic_hoist_gable_joint():
            mm = m.copy()
            if role == 'plate':
                mm.apply_translation([0.0, 0.36, 0.0])
            elif role == 'tie_beam':
                mm.apply_translation([0.0, 0.78, 0.0])
            elif role == 'hoist_beam':
                mm.apply_translation([0.0, 1.24, -0.20])
            elif role == 'brace':
                mm.apply_translation([0.0, 0.25, -0.45])
            elif role == 'pulley':
                mm.apply_translation([0.0, 0.92, -0.45])
            yield role, mm

    export(jpath, _joint_builder)
    tri, rgb, _ = reload_glb(jpath)
    return tri, rgb


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    name = 'bergen_bryggen'
    path = OUT / f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path, bryggen.members)
    tri, rgb, roles = reload_glb(path)
    j_tri, j_rgb = _exploded_hanseatic_triangles()

    views = [
        ('exterior', [-0.52, 0.28, -1.0], [0.0, 8.2, -1.5], 44.0, None),
        ('interior', [-0.42, 0.30, -1.0], [0.0, 8.2, 2.5], 28.0, (2, -5.5)),
        ('section', [0.0, 0.0, -1.0], [0.0, 8.6, 0.0], 42.0, (2, 0.0)),
        ('joinery', [-0.68, 0.24, -0.84], [0.0, 2.05, -0.35], 5.4, None),
    ]

    def filters(i):
        if i == 1:
            # Cutaway straight into the 3-story Hanseatic post-and-beam timber warehouses, stacked
            # storage decks, medieval truss lofts & narrow timber-bridged Bergen merchant alleys!
            cent = tri.mean(1)
            return (
                (cent[:, 2] > -5.5)
                & ~np.isin(roles, ['tileRed', 'tileRedDark', 'tileSlate', 'tileSlateDark', 'fjord'])
            )
        return np.ones(len(tri), bool)

    render_sheet(name, tri, rgb, views, filters, extra_panels={3: (j_tri, j_rgb)})


if __name__ == '__main__':
    main()
