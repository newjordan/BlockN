"""Export GLB & reloaded-GLB 4-panel architectural plate sheet for Minangkabau Royal Rumah Gadang Palace.

Run: python -m scripts.neon_timber_rumah_gadang_plates [--reload]
"""
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from core.architecture import neon_timber_rumah_gadang as gadang
from .castle_plates import view

OUT = Path('build/neon-showcase/world-timber')

COLORS = dict(
    ground='587846',
    stone='6e6c66',
    stoneLight='9e9a90',
    tonggak='4f311d',
    rasuak='754b2c',
    jariau='8f5d38',
    pasak='c99438',
    crimson='9c261c',
    gold='e0ad34',
    gableRed='9c261c',
    gableGold='e0ad34',
    ebony='2b2421',
    teal='2e7573',
    ijuk='33302e',
    ijukDark='211f1e',
    silver='d4d9de',
)


def export(path, builder):
    scene = trimesh.Scene()
    materials, instances = {}, {}
    for i, (role, mesh) in enumerate(builder()):
        color = COLORS.get(role, '754b2c')
        if role in ('ijuk', 'ijukDark', 'crimson', 'rasuak'):
            shift = (i * 11 % 9) - 4
            color = bytes(max(0, min(255, c + shift)) for c in bytes.fromhex(color)).hex()
        if color not in materials:
            materials[color] = trimesh.visual.material.PBRMaterial(
                baseColorFactor=list(bytes.fromhex(color + 'ff')),
                metallicFactor=0.60 if role in ('silver', 'gold') else 0.0,
                roughnessFactor=0.32 if role in ('silver', 'gold') else 0.85,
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


def _exploded_pasak_triangles():
    """Export and reload exploded Minangkabau river-stone + tonggak through-mortise + rasuak + jariau + pasak."""
    jpath = OUT / 'rumah_gadang_joinery.glb'

    def _joint_builder():
        for role, m in gadang.minangkabau_pasak_baji_joint():
            mm = m.copy()
            if role == 'stone':
                mm.apply_translation([0.0, -0.32, 0.0])
            elif role == 'rasuak':
                mm.apply_translation([0.0, 0.0, 0.45])
            elif role == 'jariau':
                mm.apply_translation([0.0, 0.45, 0.45])
            elif role == 'pasak':
                mm.apply_translation([0.16 if mm.centroid[0] > 0 else -0.16, 0.42, 0.0])
            yield role, mm

    export(jpath, _joint_builder)
    tri, rgb, _ = reload_glb(jpath)
    return tri, rgb


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    name = 'rumah_gadang'
    path = OUT / f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path, gadang.members)
    tri, rgb, roles = reload_glb(path)
    j_tri, j_rgb = _exploded_pasak_triangles()

    views = [
        ('exterior', [-0.55, 0.28, -1.0], [0.0, 8.8, -0.8], 44.0, None),
        ('interior', [-0.36, 0.30, -1.0], [0.0, 5.2, 0.5], 22.0, (2, -4.6)),
        ('section', [0.0, 0.0, -1.0], [0.0, 9.5, 0.0], 42.0, (2, 0.0)),
        ('joinery', [0.64, 0.30, 0.82], [0.15, 1.25, 0.12], 4.6, None),
    ]

    def filters(i):
        if i == 1:
            # Cutaway straight into the elevated ironwood columned hall, royal Pelaminan canopy throne,
            # raised Anjung end pavilions & soaring roof trusses above the stilt forest!
            cent = tri.mean(1)
            return (
                (cent[:, 2] > -4.5)
                & (cent[:, 1] < 10.35)
                & ~np.isin(roles, ['ijuk', 'ijukDark', 'silver', 'gableRed', 'gableGold', 'ground'])
            )
        return np.ones(len(tri), bool)

    render_sheet(name, tri, rgb, views, filters, extra_panels={3: (j_tri, j_rgb)})


if __name__ == '__main__':
    main()
