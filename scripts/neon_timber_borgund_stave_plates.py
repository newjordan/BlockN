"""Export GLB & reloaded-GLB 4-panel architectural plate sheet for Borgund Stave Cathedral.

Run: python -m scripts.neon_timber_borgund_stave_plates [--reload]
"""
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from core.architecture import neon_timber_borgund_stave as borgund
from .castle_plates import view

OUT = Path('build/neon-showcase/world-timber')

COLORS = dict(
    meadow='5c704c',
    stone='7d7a74',
    sill='6e4a2c',
    board='a87b4e',
    stave='8f5e36',
    wall='634025',
    gallery='5c3c24',
    wainscot='7a4e2c',
    trim='b58048',
    tong='a36b38',
    plate='784d2a',
    arch='b87e42',
    cross='c78d4a',
    rising='b3743b',
    falling='8f582a',
    drift='edb94c',
    collar='7d4e29',
    rafter='85552d',
    tar='2b2725',
    pitch='383330',
    charcoal='211e1d',
    barge='523622',
    crest='402a1b',
    dragon='4f321e',
    gold='d9ab43',
)


def export(path, builder):
    scene = trimesh.Scene()
    materials, instances = {}, {}
    for i, (role, mesh) in enumerate(builder()):
        color = COLORS.get(role, '764b2b')
        if role in ('tar', 'pitch', 'charcoal', 'wall'):
            shift = (i * 11 % 9) - 4
            color = bytes(max(0, min(255, c + shift)) for c in bytes.fromhex(color)).hex()
        if color not in materials:
            materials[color] = trimesh.visual.material.PBRMaterial(
                baseColorFactor=list(bytes.fromhex(color + 'ff')),
                metallicFactor=0.12 if role == 'gold' else 0.0,
                roughnessFactor=0.72 if role in ('tar', 'pitch') else 0.86,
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


def _exploded_scissor_triangles():
    """Export and reload exploded Borgund notched half-lap scissor-truss + drift pin + tongs."""
    jpath = OUT / 'borgund_stave_joinery.glb'

    def _joint_builder():
        tong_idx = 0
        for role, m in borgund.scissor_and_cross_assembly():
            mm = m.copy()
            if role == 'rising':
                mm.apply_translation([0.0, 0.0, 0.48])
            elif role == 'falling':
                mm.apply_translation([0.0, 0.0, -0.48])
            elif role == 'drift':
                mm.apply_translation([0.0, 0.0, -1.05])
            elif role == 'tong':
                dz = -0.44 if tong_idx == 0 else 0.44
                tong_idx += 1
                mm.apply_translation([0.0, -0.35, dz])
            elif role == 'collar':
                mm.apply_translation([0.0, -0.18, 0.0])
            yield role, mm
        # Short vertical mast stave segments on left/right for clamping-tong context
        for sx in (-2.4, 2.4):
            yield 'stave', borgund.cylinder_y(0.18, 6.8, 9.2, x=sx, z=0.0, sections=14)

    export(jpath, _joint_builder)
    tri, rgb, _ = reload_glb(jpath)
    return tri, rgb


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    name = 'borgund_stave'
    path = OUT / f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path, borgund.members)
    tri, rgb, roles = reload_glb(path)
    j_tri, j_rgb = _exploded_scissor_triangles()

    views = [
        ('exterior', [-0.72, 0.34, -1.0], [0.0, 9.8, 1.2], 27.5, None),
        ('interior', [-0.52, 0.28, -1.0], [0.0, 6.4, -0.5], 12.2, (2, -3.5)),
        ('section', [-1.0, 0.0, 0.0], [0.0, 10.2, 1.4], 25.5, (0, 0.0)),
        ('joinery', [0.82, 0.34, -1.0], [0.0, 9.0, 0.0], 6.4, None),
    ]

    def filters(i):
        if i == 1:
            # Cutaway showing towering cylindrical mast staves, arcade arches, tongs, X-braces & scissor trusses
            cent = tri.mean(1)
            return (
                (cent[:, 2] >= -4.4)
                & (cent[:, 2] <= 3.2)
                & (np.abs(cent[:, 0]) < 4.5)
                & (cent[:, 1] < 12.8)
                & ~np.isin(roles, ['tar', 'pitch', 'charcoal', 'barge', 'crest', 'dragon', 'meadow', 'gallery', 'wall'])
            )
        return np.ones(len(tri), bool)

    render_sheet(name, tri, rgb, views, filters, extra_panels={3: (j_tri, j_rgb)})


if __name__ == '__main__':
    main()
