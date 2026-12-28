"""Export GLB & reloaded-GLB 4-panel architectural plate sheet for Maori Carved Totara Wharenui.

Run: python -m scripts.neon_timber_maori_wharenui_plates [--reload]
"""
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from core.architecture import neon_timber_maori_wharenui as wharenui
from .castle_plates import view

OUT = Path('build/neon-showcase/world-timber')

COLORS = dict(
    ground='587846',
    stone='6e6c66',
    totara='7a4b2a',
    totaraDark='4a2c18',
    tahuhu='6b351e',
    poutokomanawa='8a2c1e',
    ochreRed='9e2b1c',
    ochreRedDark='731c12',
    heke_l='8c291b',
    heke_r='a63524',
    kaho='b88a4f',
    pin='3b2214',
    flaxDark='292522',
    reedCream='e6d5ad',
    paua='2db8b0',
    roof='54463b',
    roofDark='3d322a',
)


def export(path, builder):
    scene = trimesh.Scene()
    materials, instances = {}, {}
    for i, (role, mesh) in enumerate(builder()):
        color = COLORS.get(role, '7a4b2a')
        if role in ('roof', 'roofDark', 'totara', 'ochreRed'):
            shift = (i * 11 % 11) - 5
            color = bytes(max(0, min(255, c + shift)) for c in bytes.fromhex(color)).hex()
        if color not in materials:
            materials[color] = trimesh.visual.material.PBRMaterial(
                baseColorFactor=list(bytes.fromhex(color + 'ff')),
                metallicFactor=0.45 if role == 'paua' else 0.0,
                roughnessFactor=0.30 if role == 'paua' else 0.82,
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


def _exploded_wharenui_triangles():
    """Export and reload exploded Maori poutokomanawa heart-post + tahuhu ridgepole + heke rafters + kaho."""
    jpath = OUT / 'maori_wharenui_joinery.glb'

    def _joint_builder():
        for role, m in wharenui.maori_tahuhu_heke_joint():
            mm = m.copy()
            if role == 'tahuhu':
                mm.apply_translation([0.0, 0.45, 0.0])
            elif role == 'heke_l':
                mm.apply_translation([-0.42, 0.45, 0.0])
            elif role == 'heke_r':
                mm.apply_translation([0.42, 0.45, 0.0])
            elif role == 'kaho':
                mm.apply_translation([0.55, 0.88, 0.0])
            elif role == 'pin':
                mm.apply_translation([0.0, 0.22, 0.55])
            yield role, mm

    export(jpath, _joint_builder)
    tri, rgb, _ = reload_glb(jpath)
    return tri, rgb


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    name = 'maori_wharenui'
    path = OUT / f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path, wharenui.members)
    tri, rgb, roles = reload_glb(path)
    j_tri, j_rgb = _exploded_wharenui_triangles()

    views = [
        ('exterior', [-0.62, 0.30, -1.0], [0.0, 4.6, -0.5], 30.0, None),
        ('interior', [-0.36, 0.30, -1.0], [0.0, 4.0, 2.2], 16.5, (2, -5.8)),
        ('section', [0.0, 0.0, -1.0], [0.0, 4.8, 0.0], 19.5, (2, -1.0)),
        ('joinery', [0.58, 0.30, 0.88], [0.10, 1.65, 0.08], 5.0, None),
    ]

    def filters(i):
        if i == 1:
            # Cutaway straight into the ancestral Wharenui interior: colossal tahuhu ridgepole,
            # carved poutokomanawa heart-posts, kowhaiwhai heke rafters, carved poupou & tukutuku lattice!
            cent = tri.mean(1)
            return (
                (cent[:, 2] > -5.8)
                & ~np.isin(roles, ['roof', 'roofDark', 'ground'])
            )
        return np.ones(len(tri), bool)

    render_sheet(name, tri, rgb, views, filters, extra_panels={3: (j_tri, j_rgb)})


if __name__ == '__main__':
    main()
