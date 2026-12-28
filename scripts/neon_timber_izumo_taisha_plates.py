"""Export GLB & reloaded-GLB 4-panel architectural plate sheet for Izumo Taisha Honden Grand Sanctuary.

Run: python -m scripts.neon_timber_izumo_taisha_plates [--reload]
"""
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from core.architecture import neon_timber_izumo_taisha as izumo
from .castle_plates import view

OUT = Path('build/neon-showcase/world-timber')

COLORS = dict(
    gravel='dedad0',
    stone='8a8780',
    stoneDark='5e5c57',
    hinoki='d4b07f',
    hinokiWarm='c7a16f',
    hinokiDark='9e7849',
    heartPillar='bf955e',
    log_a='cca36e',
    log_b='ba905b',
    log_c='d9b382',
    core_pin='8c6334',
    band='d9a834',
    nuki='a67d4b',
    straw='d6b963',
    bark='4a3b30',
    barkDark='362a21',
    gold='e8bc3c',
)


def export(path, builder):
    scene = trimesh.Scene()
    materials, instances = {}, {}
    for i, (role, mesh) in enumerate(builder()):
        color = COLORS.get(role, 'd4b07f')
        if role in ('bark', 'barkDark', 'hinoki', 'hinokiWarm'):
            shift = (i * 11 % 11) - 5
            color = bytes(max(0, min(255, c + shift)) for c in bytes.fromhex(color)).hex()
        if color not in materials:
            materials[color] = trimesh.visual.material.PBRMaterial(
                baseColorFactor=list(bytes.fromhex(color + 'ff')),
                metallicFactor=0.55 if role in ('gold', 'band') else 0.0,
                roughnessFactor=0.35 if role in ('gold', 'band') else 0.82,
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


def _exploded_uzubashira_triangles():
    """Export and reload exploded Izumo Taisha Uzubashira 3-log bundled super-column + core + bands + nuki."""
    jpath = OUT / 'izumo_taisha_joinery.glb'

    def _joint_builder():
        for role, m in izumo.izumo_uzubashira_bundled_column_joint():
            mm = m.copy()
            if role == 'log_a':
                mm.apply_translation([0.26, 0.0, 0.15])
            elif role == 'log_b':
                mm.apply_translation([-0.26, 0.0, 0.15])
            elif role == 'log_c':
                mm.apply_translation([0.0, 0.0, -0.30])
            elif role == 'core_pin':
                mm.apply_translation([0.0, 0.65, 0.0])
            elif role == 'band':
                mm.apply_translation([0.0, 0.35 if mm.centroid[1] > 1.2 else -0.35, 0.0])
            elif role == 'nuki':
                mm.apply_translation([0.0, 0.0, -0.78])
            yield role, mm

    export(jpath, _joint_builder)
    tri, rgb, _ = reload_glb(jpath)
    return tri, rgb


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    name = 'izumo_taisha'
    path = OUT / f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path, izumo.members)
    tri, rgb, roles = reload_glb(path)
    j_tri, j_rgb = _exploded_uzubashira_triangles()

    views = [
        ('exterior', [-0.62, 0.28, -1.0], [0.0, 12.2, -1.5], 40.0, None),
        ('interior', [-0.46, 0.28, -1.0], [0.0, 10.2, 0.5], 24.0, (2, -5.2)),
        ('section', [0.0, 0.0, -1.0], [0.0, 13.0, 0.0], 34.0, (2, -0.5)),
        ('joinery', [-0.62, 0.32, -0.86], [0.0, 1.35, -0.15], 4.2, None),
    ]

    def filters(i):
        if i == 1:
            # Cutaway straight into the unpainted hinoki sanctuary showing the colossal central
            # Shin-no-Mihashira heart-pillar, elevated inner goshinza shrine & double king-post roof frame!
            cent = tri.mean(1)
            return (
                (cent[:, 2] > -5.2)
                & (cent[:, 2] < 7.2)
                & (np.abs(cent[:, 0]) < 8.6)
                & ~np.isin(roles, ['bark', 'barkDark', 'gravel'])
            )
        return np.ones(len(tri), bool)

    render_sheet(name, tri, rgb, views, filters, extra_panels={3: (j_tri, j_rgb)})


if __name__ == '__main__':
    main()
