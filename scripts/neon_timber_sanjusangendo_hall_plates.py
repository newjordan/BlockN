"""Export GLB & reloaded-GLB 4-panel architectural plate sheet for Kyoto Sanjusangendo Temple Hall.

Run: python -m scripts.neon_timber_sanjusangendo_hall_plates [--reload]
"""
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from core.architecture import neon_timber_sanjusangendo_hall as sanju
from .castle_plates import view

OUT = Path('build/neon-showcase/world-timber')

COLORS = dict(
    gravel='dedad0',
    granite='7a7873',
    graniteLight='9c9992',
    floor='694b34',
    plaster='f2ede2',
    hashira='a83424',
    daito='942b1c',
    hijiki='b53b2a',
    makito='8c2618',
    koryo='8a5d3b',
    kaerumata='a63524',
    purlin='754c2e',
    doorDark='5c2118',
    tile='5e6369',
    tileDark='474c52',
    ridge='3b3f45',
    gold='f0c03e',
    goldDark='cc9c24',
)


def export(path, builder):
    scene = trimesh.Scene()
    materials, instances = {}, {}
    for i, (role, mesh) in enumerate(builder()):
        color = COLORS.get(role, 'a83424')
        if role in ('tile', 'tileDark', 'granite', 'gold'):
            shift = (i * 11 % 11) - 5
            color = bytes(max(0, min(255, c + shift)) for c in bytes.fromhex(color)).hex()
        if color not in materials:
            materials[color] = trimesh.visual.material.PBRMaterial(
                baseColorFactor=list(bytes.fromhex(color + 'ff')),
                metallicFactor=0.65 if role in ('gold', 'goldDark') else 0.0,
                roughnessFactor=0.30 if role in ('gold', 'goldDark') else 0.78,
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


def _exploded_wayo_triangles():
    """Export and reload exploded Kamakura Wayo column + daito + mitsuto bracket + rainbow koryo + kaerumata."""
    jpath = OUT / 'sanjusangendo_hall_joinery.glb'

    def _joint_builder():
        for role, m in sanju.wayo_koryo_kaerumata_joint():
            mm = m.copy()
            if role == 'daito':
                mm.apply_translation([0.0, 0.34, 0.0])
            elif role == 'hijiki':
                mm.apply_translation([0.0, 0.68, 0.0])
            elif role == 'makito':
                mm.apply_translation([0.0, 1.00, 0.0])
            elif role == 'koryo':
                mm.apply_translation([0.0, 1.38, 0.0])
            elif role == 'kaerumata':
                mm.apply_translation([0.0, 1.82, 0.0])
            elif role == 'purlin':
                mm.apply_translation([0.0, 2.28, 0.0])
            yield role, mm

    export(jpath, _joint_builder)
    tri, rgb, _ = reload_glb(jpath)
    return tri, rgb


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    name = 'sanjusangendo_hall'
    path = OUT / f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path, sanju.members)
    tri, rgb, roles = reload_glb(path)
    j_tri, j_rgb = _exploded_wayo_triangles()

    views = [
        ('exterior', [-0.72, 0.34, -0.82], [0.0, 7.2, -1.0], 68.0, None),
        ('interior', [-0.46, 0.28, -1.0], [0.0, 4.6, 1.0], 26.0, (2, -5.8)),
        ('section', [-1.0, 0.0, 0.0], [0.0, 7.8, 0.0], 26.0, (0, 0.0)),
        ('joinery', [0.58, 0.24, 0.88], [0.0, 2.95, 0.0], 6.4, None),
    ]

    def filters(i):
        if i == 1:
            # Cutaway straight into the glittering interior sanctuary: colossal central seated Golden
            # Senju Kannon flanked by stepped altar galleries of hundreds of standing Golden Kannon!
            cent = tri.mean(1)
            return (
                (cent[:, 2] > -5.5)
                & (cent[:, 1] < 9.5)
                & ~np.isin(roles, ['tile', 'tileDark', 'ridge', 'gravel'])
            )
        return np.ones(len(tri), bool)

    render_sheet(name, tri, rgb, views, filters, extra_panels={3: (j_tri, j_rgb)})


if __name__ == '__main__':
    main()
