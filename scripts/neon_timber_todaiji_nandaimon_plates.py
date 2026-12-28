"""Export GLB & reloaded-GLB 4-panel architectural plate sheet for Todai-ji Nandaimon Gate.

Run: python -m scripts.neon_timber_todaiji_nandaimon_plates [--reload]
"""
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from core.architecture import neon_timber_todaiji_nandaimon as gate
from .castle_plates import view

OUT = Path('build/neon-showcase/world-timber')

COLORS = dict(
    gravel='c9c2b4',
    stone='948e82',
    stoneLight='ada79b',
    stoneCap='bfbab0',
    flag='b8b2a6',
    hashira='8c5d38',
    beam='7a4e2e',
    nuki='9e6b42',
    kusabi='eab648',
    sashi1='a66d3e',
    sashi2='8f5b32',
    sashi3='b57a47',
    makito='c48c52',
    rafter='9c6a3e',
    lattice='6e4427',
    plaster='ece5d5',
    nio='753a28',
    kawara='424954',
    kawaraDark='333842',
    roll='545c69',
    ridge='2b3038',
    gold='f0be3e',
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


def _exploded_daibutsuyo_triangles():
    """Export and reload exploded 1199 Daibutsuyo pierced-column sashihijiki + wedged nuki joint."""
    jpath = OUT / 'todaiji_nandaimon_joinery.glb'

    def _joint_builder():
        k_idx = 0
        for role, m in gate.daibutsuyo_pierced_joint():
            mm = m.copy()
            if role == 'sashi1':
                mm.apply_translation([0.0, 0.0, 0.72])
            elif role == 'sashi2':
                mm.apply_translation([0.0, 0.0, -0.82])
            elif role == 'sashi3':
                mm.apply_translation([0.0, 0.0, 0.92])
            elif role == 'nuki':
                mm.apply_translation([0.95, 0.0, 0.0])
            elif role == 'kusabi':
                dx = -0.35 if k_idx == 0 else 0.35
                k_idx += 1
                mm.apply_translation([dx, 0.24, -0.58])
            elif role == 'makito':
                y_mid = mm.centroid[1]
                if y_mid < 1.0:
                    mm.apply_translation([0.0, 0.22, 0.72])
                elif y_mid < 1.7:
                    mm.apply_translation([0.0, 0.22, -0.82])
                else:
                    mm.apply_translation([0.0, 0.22, 0.92])
            yield role, mm

    export(jpath, _joint_builder)
    tri, rgb, _ = reload_glb(jpath)
    return tri, rgb


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    name = 'todaiji_nandaimon'
    path = OUT / f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path, gate.members)
    tri, rgb, roles = reload_glb(path)
    j_tri, j_rgb = _exploded_daibutsuyo_triangles()

    views = [
        ('exterior', [-0.62, 0.34, -1.0], [0.0, 12.0, 0.0], 45.0, None),
        ('interior', [-0.46, 0.22, -1.0], [0.0, 11.2, 0.0], 24.5, (2, -5.6)),
        ('section', [-1.0, 0.0, 0.0], [0.0, 13.0, 0.0], 34.0, (0, 0.0)),
        ('joinery', [0.78, 0.36, -0.88], [0.1, 0.95, 0.0], 6.4, None),
    ]

    def filters(i):
        if i == 1:
            # Cutaway revealing all 18 towering cypress columns, 6-tier pierced sashihijiki, nuki & Nio guardians!
            cent = tri.mean(1)
            is_gable_strut = (roles == 'beam') & (cent[:, 1] > 19.9) & (np.abs(cent[:, 0]) > 9.8)
            return (
                (cent[:, 1] >= gate.PODIUM_Y - 0.3)
                & (cent[:, 1] < 24.0)
                & ~is_gable_strut
                & ~np.isin(roles, ['kawara', 'kawaraDark', 'roll', 'ridge', 'rafter', 'gravel', 'plaster', 'lattice'])
            )
        return np.ones(len(tri), bool)

    render_sheet(name, tri, rgb, views, filters, extra_panels={3: (j_tri, j_rgb)})


if __name__ == '__main__':
    main()
