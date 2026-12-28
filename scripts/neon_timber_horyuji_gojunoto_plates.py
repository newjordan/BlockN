"""Export GLB & reloaded-GLB 4-panel architectural plate sheet for Nara Horyu-ji Five-Story Pagoda.

Run: python -m scripts.neon_timber_horyuji_gojunoto_plates [--reload]
"""
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from core.architecture import neon_timber_horyuji_gojunoto as horyu
from .castle_plates import view

OUT = Path('build/neon-showcase/world-timber')

COLORS = dict(
    gravel='cfc8b8',
    stone='a8a296',
    stoneLight='bfb9ac',
    stoneCap='cfc9bc',
    stoneDark='757067',
    shinbashira='c98c47',
    column='9e2e24',
    daito='8c2a21',
    hijiki='a8362a',
    kumohijiki='c44d2b',
    kumoto='d98c36',
    makito='e0a838',
    keta='7d261e',
    board='ba8b58',
    rafter='8f3d28',
    plaster='f2ecdc',
    kawara='424954',
    kawaraDark='333842',
    roll='545c69',
    ridge='2b3038',
    bronze='545c52',
    gold='f0c03e',
)


def export(path, builder):
    scene = trimesh.Scene()
    materials, instances = {}, {}
    for i, (role, mesh) in enumerate(builder()):
        color = COLORS.get(role, '8f653e')
        if role in ('kawara', 'kawaraDark', 'stone', 'stoneLight'):
            shift = (i * 11 % 11) - 5
            color = bytes(max(0, min(255, c + shift)) for c in bytes.fromhex(color)).hex()
        if color not in materials:
            materials[color] = trimesh.visual.material.PBRMaterial(
                baseColorFactor=list(bytes.fromhex(color + 'ff')),
                metallicFactor=0.30 if role in ('gold', 'bronze') else 0.0,
                roughnessFactor=0.48 if role in ('gold', 'bronze', 'kawara', 'roll') else 0.85,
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


def _exploded_kumohijiki_triangles():
    """Export and reload exploded 670 AD Asuka-period cloud-shaped kumohijiki bracket assembly."""
    jpath = OUT / 'horyuji_gojunoto_joinery.glb'

    def _joint_builder():
        offsets = {
            'column': 0.0,
            'daito': 0.14,
            'hijiki': 0.42,
            'makito': 0.62,
            'kumohijiki': 0.78,
            'kumoto': 1.06,
            'keta': 1.36,
        }
        for role, m in horyu.asuka_kumohijiki_bracket():
            yield role, m.copy().apply_translation([0.0, offsets[role], 0.0])

    export(jpath, _joint_builder)
    tri, rgb, _ = reload_glb(jpath)
    return tri, rgb


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    name = 'horyuji_gojunoto'
    path = OUT / f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path, horyu.members)
    tri, rgb, roles = reload_glb(path)
    j_tri, j_rgb = _exploded_kumohijiki_triangles()

    views = [
        ('exterior', [-0.62, 0.28, -1.0], [0.0, 16.0, 0.0], 37.5, None),
        ('interior', [-0.54, 0.28, -1.0], [0.0, 11.5, 0.0], 19.5, (2, -2.5)),
        ('section', [-1.0, 0.0, 0.0], [0.0, 16.5, 0.0], 36.5, (0, 0.0)),
        ('joinery', [0.80, 0.36, 0.80], [0.0, 0.92, 0.28], 3.8, None),
    ]

    def filters(i):
        if i == 1:
            # Cutaway revealing the colossal 32m independent seismic shinbashira pendulum column,
            # ground Shumisen altar, seismic floor-ring air-gap & 5 tapering Asuka timber stories!
            cent = tri.mean(1)
            is_bell = (roles == 'gold') & (np.hypot(cent[:, 0], cent[:, 2]) > 3.0)
            return (
                (cent[:, 1] >= horyu.PODIUM_Y - 0.3)
                & (cent[:, 1] < 24.5)
                & ~is_bell
                & ~np.isin(roles, ['kawara', 'kawaraDark', 'roll', 'ridge', 'rafter', 'gravel', 'plaster'])
            )
        return np.ones(len(tri), bool)

    render_sheet(name, tri, rgb, views, filters, extra_panels={3: (j_tri, j_rgb)})


if __name__ == '__main__':
    main()
