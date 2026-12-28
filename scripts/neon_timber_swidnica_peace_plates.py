"""Export GLB & reloaded-GLB 4-panel architectural plate sheet for Swidnica Church of Peace.

Run: python -m scripts.neon_timber_swidnica_peace_plates [--reload]
"""
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from core.architecture import neon_timber_swidnica_peace as swidnica
from .castle_plates import view

OUT = Path('build/neon-showcase/world-timber')

COLORS = dict(
    meadow='687854',
    stone='8f8a80',
    plaster='ede6d4',
    glass='4e7391',
    post='573a25',
    girtX='6b472d',
    girtZ='7d5436',
    braceX='8a5e3c',
    braceZ='754e31',
    peg='ebb946',
    column='784e30',
    board='ba8f60',
    pew='875a38',
    emporeCream='f2ead8',
    emporeBlue='365d8c',
    altar='6e3124',
    pipe='d4d9df',
    gold='f0c03e',
    shake='634a3a',
    shingleDark='4f3a2d',
    ridge='3b2b21',
    copper='4c8572',
)


def export(path, builder):
    scene = trimesh.Scene()
    materials, instances = {}, {}
    for i, (role, mesh) in enumerate(builder()):
        color = COLORS.get(role, '8f653e')
        if role in ('shake', 'shingleDark', 'plaster', 'stone'):
            shift = (i * 11 % 11) - 5
            color = bytes(max(0, min(255, c + shift)) for c in bytes.fromhex(color)).hex()
        if color not in materials:
            materials[color] = trimesh.visual.material.PBRMaterial(
                baseColorFactor=list(bytes.fromhex(color + 'ff')),
                metallicFactor=0.28 if role in ('gold', 'pipe', 'copper') else 0.0,
                roughnessFactor=0.52 if role in ('gold', 'pipe', 'copper', 'glass') else 0.85,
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


def _exploded_fachwerk_triangles():
    """Export and reload exploded Silesian Fachwerk corner post + crossed girts + K-braces + pegs."""
    jpath = OUT / 'swidnica_peace_joinery.glb'

    def _joint_builder():
        p_idx = 0
        for role, m in swidnica.fachwerk_corner_node():
            mm = m.copy()
            if role == 'girtX':
                mm.apply_translation([0.55, 0.0, 0.0])
            elif role == 'girtZ':
                mm.apply_translation([0.0, 0.0, 0.55])
            elif role == 'braceX':
                mm.apply_translation([0.55, -0.42, 0.0])
            elif role == 'braceZ':
                mm.apply_translation([0.0, -0.42, 0.55])
            elif role == 'peg':
                if p_idx == 0:
                    mm.apply_translation([0.0, 0.0, -0.45])
                elif p_idx == 1:
                    mm.apply_translation([-0.45, 0.0, 0.0])
                elif p_idx == 2:
                    mm.apply_translation([0.55, -0.18, -0.40])
                else:
                    mm.apply_translation([-0.40, -0.18, 0.55])
                p_idx += 1
            yield role, mm

    export(jpath, _joint_builder)
    tri, rgb, _ = reload_glb(jpath)
    return tri, rgb


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    name = 'swidnica_peace'
    path = OUT / f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path, swidnica.members)
    tri, rgb, roles = reload_glb(path)
    j_tri, j_rgb = _exploded_fachwerk_triangles()

    views = [
        ('exterior', [-0.72, 0.36, -1.0], [0.0, 11.8, 0.0], 54.0, None),
        ('interior', [-0.28, 0.16, -1.0], [0.0, 7.6, 5.0], 22.0, (2, -10.5)),
        ('section', [0.0, 0.0, -1.0], [0.0, 13.8, 0.0], 37.0, (2, -0.5)),
        ('joinery', [0.82, 0.38, 0.82], [0.55, -0.15, 0.55], 4.6, None),
    ]

    def filters(i):
        if i == 1:
            # Soaring Baroque interior looking down the nave: 3-tier blue/gold Emporen galleries, barrel vault & gilded High Altar!
            cent = tri.mean(1)
            return (
                (cent[:, 1] < 15.2)
                & ~np.isin(roles, ['shake', 'shingleDark', 'ridge', 'copper', 'meadow'])
            )
        if i == 2:
            # Transverse section straight through the crossing, Emporen balconies, barrel vault, attic king-post trusses & copper fleche!
            cent = tri.mean(1)
            return cent[:, 2] >= -0.8
        return np.ones(len(tri), bool)

    render_sheet(name, tri, rgb, views, filters, extra_panels={3: (j_tri, j_rgb)})


if __name__ == '__main__':
    main()
