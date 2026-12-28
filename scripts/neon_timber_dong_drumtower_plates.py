"""Export GLB & reloaded-GLB 4-panel architectural plate sheet for Guizhou Dong 13-Tier Drum Tower.

Run: python -m scripts.neon_timber_dong_drumtower_plates [--reload]
"""
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from core.architecture import neon_timber_dong_drumtower as dong
from .castle_plates import view

OUT = Path('build/neon-showcase/world-timber')

COLORS = dict(
    plaza='b5afa2',
    stone='948e82',
    stoneLight='b0aaa0',
    stoneDark='6b675f',
    ember='d95426',
    coreMast='754424',
    outerCol='8c5530',
    chuanX='a86939',
    chuanZ='8f552b',
    guazhu='b87946',
    rafter='9e6436',
    wall='633d23',
    bench='9c6a3f',
    drum='ad3424',
    frieze='efeae0',
    indigo='284973',
    tile='424952',
    tileDark='31373e',
    pin='f0be46',
    gold='f0c03e',
)


def export(path, builder):
    scene = trimesh.Scene()
    materials, instances = {}, {}
    for i, (role, mesh) in enumerate(builder()):
        color = COLORS.get(role, '8f653e')
        if role in ('tile', 'tileDark', 'stone', 'wall'):
            shift = (i * 11 % 11) - 5
            color = bytes(max(0, min(255, c + shift)) for c in bytes.fromhex(color)).hex()
        if color not in materials:
            materials[color] = trimesh.visual.material.PBRMaterial(
                baseColorFactor=list(bytes.fromhex(color + 'ff')),
                metallicFactor=0.20 if role == 'gold' else 0.0,
                roughnessFactor=0.60 if role in ('tile', 'gold') else 0.86,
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


def _exploded_chuandou_triangles():
    """Export and reload exploded Guizhou Dong Chuandou pierced-column radial cantilever hub."""
    jpath = OUT / 'dong_drumtower_joinery.glb'

    def _joint_builder():
        p_idx = 0
        for role, m in dong.chuandou_pierced_hub():
            mm = m.copy()
            if role == 'chuanX':
                mm.apply_translation([0.52, 0.0, 0.0])
            elif role == 'chuanZ':
                mm.apply_translation([0.0, 0.0, -0.62])
            elif role == 'guazhu':
                mm.apply_translation([0.52, 0.36, 0.0])
            elif role == 'rafter':
                mm.apply_translation([0.52, 0.72, 0.0])
            elif role == 'pin':
                if p_idx == 0:
                    mm.apply_translation([0.52, 0.34, 0.0])
                else:
                    mm.apply_translation([0.0, 0.34, -0.62])
                p_idx += 1
            yield role, mm

    export(jpath, _joint_builder)
    tri, rgb, _ = reload_glb(jpath)
    return tri, rgb


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    name = 'dong_drumtower'
    path = OUT / f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path, dong.members)
    tri, rgb, roles = reload_glb(path)
    j_tri, j_rgb = _exploded_chuandou_triangles()

    views = [
        ('exterior', [-0.62, 0.28, -1.0], [0.0, 14.5, 0.0], 33.5, None),
        ('interior', [-0.52, 0.30, -1.0], [0.0, 9.2, 0.0], 19.5, (2, -3.5)),
        ('section', [-1.0, 0.0, 0.0], [0.0, 14.8, 0.0], 33.0, (0, 0.0)),
        ('joinery', [0.68, 0.38, -0.92], [0.75, 0.72, -0.1], 4.8, None),
    ]

    def filters(i):
        if i == 1:
            # Cutaway revealing the 4 towering leigongzhu cedar masts, 13-tier Chuandou radial ties, hearth & council drum!
            cent = tri.mean(1)
            return (
                (cent[:, 1] >= dong.PLINTH_Y - 0.15)
                & (cent[:, 1] < 21.0)
                & ~np.isin(roles, ['tile', 'tileDark', 'wall', 'frieze', 'indigo', 'plaza', 'guazhu'])
            )
        return np.ones(len(tri), bool)

    render_sheet(name, tri, rgb, views, filters, extra_panels={3: (j_tri, j_rgb)})


if __name__ == '__main__':
    main()
