"""Export GLB & reloaded-GLB 4-panel architectural plate sheet for Chengyang Five-Pavilion Wind-and-Rain Bridge.

Run: python -m scripts.neon_timber_chengyang_windrain_plates [--reload]
"""
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from core.architecture import neon_timber_chengyang_windrain as chengyang
from .castle_plates import view

OUT = Path('build/neon-showcase/world-timber')

COLORS = dict(
    river='3d8c85',
    bank='5e7849',
    stone='7d7a73',
    stoneLight='9c9990',
    stoneDark='5e5c56',
    fir='825735',
    firLight='9c6c46',
    firDark='54361e',
    column='754b2c',
    chuanfang='91633d',
    eave_plate='6e4628',
    feiyan='a87549',
    peg='d4a559',
    crimson='9e2b20',
    pavDrum='9e2b20',
    pavDrumDark='54361e',
    pavCol='754b2c',
    tile='4b5057',
    tileDark='363a40',
    ridgeWhite='ebe6dc',
    gold='f0c03e',
)


def export(path, builder):
    scene = trimesh.Scene()
    materials, instances = {}, {}
    for i, (role, mesh) in enumerate(builder()):
        color = COLORS.get(role, '825735')
        if role in ('tile', 'tileDark', 'stone', 'fir'):
            shift = (i * 11 % 11) - 5
            color = bytes(max(0, min(255, c + shift)) for c in bytes.fromhex(color)).hex()
        if color not in materials:
            materials[color] = trimesh.visual.material.PBRMaterial(
                baseColorFactor=list(bytes.fromhex(color + 'ff')),
                metallicFactor=0.50 if role == 'gold' else 0.0,
                roughnessFactor=0.35 if role in ('gold', 'river') else 0.82,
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


def _exploded_dong_triangles():
    """Export and reload exploded Dong chuandou column + through-tie chuanfang + eave plate + feiyan + peg."""
    jpath = OUT / 'chengyang_windrain_joinery.glb'

    def _joint_builder():
        for role, m in chengyang.dong_chuandou_cantilever_joint():
            mm = m.copy()
            if role == 'chuanfang':
                mm.apply_translation([0.0, 0.0, 0.48])
            elif role == 'peg':
                mm.apply_translation([0.38, 0.0, 0.48])
            elif role == 'eave_plate':
                mm.apply_translation([0.0, 0.42, 0.0])
            elif role == 'feiyan':
                mm.apply_translation([0.0, 0.88, 0.14])
            yield role, mm

    export(jpath, _joint_builder)
    tri, rgb, _ = reload_glb(jpath)
    return tri, rgb


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    name = 'chengyang_windrain'
    path = OUT / f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path, chengyang.members)
    tri, rgb, roles = reload_glb(path)
    j_tri, j_rgb = _exploded_dong_triangles()

    views = [
        ('exterior', [-0.46, 0.30, -1.0], [0.0, 10.5, 0.0], 64.0, None),
        ('interior', [-0.88, 0.24, -0.52], [-1.0, 6.8, 0.0], 19.5, None),
        ('section', [0.0, 0.0, -1.0], [0.0, 11.5, 0.0], 62.0, (2, 0.0)),
        ('joinery', [0.68, 0.28, 0.80], [0.08, 2.05, 0.15], 5.6, None),
    ]

    def filters(i):
        if i == 1:
            # Cutaway straight along the covered Dong Wind-and-Rain bridge gallery showing the stepped
            # fir cantilever arms over stone cutwater piers, beauty-rest benches & chuandou roof trusses!
            cent = tri.mean(1)
            return (
                (cent[:, 0] > -15.5)
                & (cent[:, 0] < 15.5)
                & (cent[:, 1] < 10.8)
                & ~np.isin(roles, ['tile', 'tileDark', 'ridgeWhite', 'pavDrum', 'pavDrumDark', 'pavCol', 'bank'])
            )
        return np.ones(len(tri), bool)

    render_sheet(name, tri, rgb, views, filters, extra_panels={3: (j_tri, j_rgb)})


if __name__ == '__main__':
    main()
