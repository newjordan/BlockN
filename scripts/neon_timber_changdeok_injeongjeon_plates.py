"""Export GLB & reloaded-GLB 4-panel architectural plate sheet for Changdeokgung Injeongjeon.

Run: python -m scripts.neon_timber_changdeok_injeongjeon_plates [--reload]
"""
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from core.architecture import neon_timber_changdeok_injeongjeon as hall
from .castle_plates import view

OUT = Path('build/neon-showcase/world-timber')

COLORS = dict(
    courtyard='c4beb2',
    granite='b5afa2',
    graniteLight='cfc9bc',
    graniteCap='ded8cc',
    paving='8f897e',
    bronze='4f5c52',
    column='a82822',
    beam='8f241f',
    screen='94241e',
    paper='ede6d4',
    dancheongGreen='26755c',
    dancheongRed='bd3228',
    dancheongBlue='244a7a',
    judo='1e6b54',
    cheomcha='267d64',
    cheomchaUpper='235282',
    salmi='c43927',
    salmiUpper='d97a26',
    soro='e0a838',
    giwa='434852',
    giwaDark='32363e',
    roll='565c69',
    yangseong='ebe6db',
    japsang='8a7e6e',
    gold='f0c03e',
)


def export(path, builder):
    scene = trimesh.Scene()
    materials, instances = {}, {}
    for i, (role, mesh) in enumerate(builder()):
        color = COLORS.get(role, '8f653e')
        if role in ('giwa', 'giwaDark', 'granite', 'graniteLight'):
            shift = (i * 11 % 11) - 5
            color = bytes(max(0, min(255, c + shift)) for c in bytes.fromhex(color)).hex()
        if color not in materials:
            materials[color] = trimesh.visual.material.PBRMaterial(
                baseColorFactor=list(bytes.fromhex(color + 'ff')),
                metallicFactor=0.18 if role in ('gold', 'bronze') else 0.0,
                roughnessFactor=0.62 if role in ('giwa', 'roll', 'gold') else 0.85,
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


def _exploded_dapo_triangles():
    """Export and reload exploded Joseon multi-tier dapo bracket set with ox-tongue salmi levers."""
    jpath = OUT / 'changdeok_injeongjeon_joinery.glb'

    def _joint_builder():
        offsets = {
            'judo': 0.0,
            'cheomcha': 0.24,
            'salmi': 0.56,
            'cheomchaUpper': 0.90,
            'salmiUpper': 1.24,
        }
        yield 'column', hall.cylinder_y(0.24, -0.58, 0.0, sections=16)
        for role, m in hall.dapo_bracket(scale=1.0):
            if role == 'soro':
                y_min = m.bounds[0, 1]
                if y_min < 0.50:
                    dy = 0.42
                elif y_min < 0.70:
                    dy = 1.08
                else:
                    dy = 1.44
            else:
                dy = offsets[role]
            yield role, m.copy().apply_translation([0.0, dy, 0.0])

    export(jpath, _joint_builder)
    tri, rgb, _ = reload_glb(jpath)
    return tri, rgb


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    name = 'changdeok_injeongjeon'
    path = OUT / f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path, hall.members)
    tri, rgb, roles = reload_glb(path)
    j_tri, j_rgb = _exploded_dapo_triangles()

    views = [
        ('exterior', [-0.62, 0.36, -1.0], [0.0, 9.6, -2.5], 45.0, None),
        ('interior', [-0.32, 0.24, -1.0], [0.0, 7.6, 1.5], 16.5, (2, -5.0)),
        ('section', [-1.0, 0.0, 0.0], [0.0, 11.2, -1.0], 35.0, (0, 0.0)),
        ('joinery', [0.76, 0.36, 0.84], [0.0, 0.90, 0.18], 3.35, None),
    ]

    def filters(i):
        if i == 1:
            # Cutaway straight into the royal throne chamber: eojwa throne, datjib canopy & Irworobongdo screen!
            cent = tri.mean(1)
            is_roof_gold = (roles == 'gold') & (cent[:, 1] > 15.0)
            is_roof_green = (roles == 'dancheongGreen') & ((cent[:, 1] > 9.0) & (cent[:, 1] < 13.0) | (cent[:, 1] > 14.5))
            # Exclude front clipped tie-beam stubs & outer wall beams behind cut plane
            is_front_stub = (roles == 'beam') & (cent[:, 1] < 10.0) & (cent[:, 2] < -3.6)
            return (
                (cent[:, 1] >= hall.WOLDAE_TOP - 0.3)
                & (cent[:, 1] < 14.6)
                & (cent[:, 2] > -7.2)
                & (np.abs(cent[:, 0]) < 9.5)
                & ~is_roof_gold
                & ~is_roof_green
                & ~is_front_stub
                & ~np.isin(roles, ['giwa', 'giwaDark', 'roll', 'yangseong', 'japsang', 'courtyard', 'screen', 'paper'])
            )
        return np.ones(len(tri), bool)

    render_sheet(name, tri, rgb, views, filters, extra_panels={3: (j_tri, j_rgb)})


if __name__ == '__main__':
    main()
