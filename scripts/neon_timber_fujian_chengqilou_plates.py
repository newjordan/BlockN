"""Export GLB & reloaded-GLB 4-panel architectural plate sheet for Fujian Chengqilou Four-Ring Tulou Fortress.

Run: python -m scripts.neon_timber_fujian_chengqilou_plates [--reload]
"""
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from core.architecture import neon_timber_fujian_chengqilou as tulou
from .castle_plates import view

OUT = Path('build/neon-showcase/world-timber')

COLORS = dict(
    ground='587846',
    courtyard='b5a890',
    stone='7d7a73',
    earth='cfa774',
    earthWarm='bf9765',
    fir='7d5432',
    firLight='9c6c46',
    firDark='4f321c',
    column='6e4829',
    radial_beam='8a5c38',
    ring_beam='996840',
    rail_post='784f2e',
    pin='d9ab5b',
    crimson='a62b20',
    tile='4b5057',
    tileDark='363a40',
    ridge='2b2e33',
    gold='f0c03e',
)


def export(path, builder):
    scene = trimesh.Scene()
    materials, instances = {}, {}
    for i, (role, mesh) in enumerate(builder()):
        color = COLORS.get(role, 'cfa774')
        if role in ('tile', 'tileDark', 'earth', 'earthWarm', 'fir'):
            shift = (i * 11 % 11) - 5
            color = bytes(max(0, min(255, c + shift)) for c in bytes.fromhex(color)).hex()
        if color not in materials:
            materials[color] = trimesh.visual.material.PBRMaterial(
                baseColorFactor=list(bytes.fromhex(color + 'ff')),
                metallicFactor=0.50 if role == 'gold' else 0.0,
                roughnessFactor=0.35 if role == 'gold' else 0.85,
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


def _exploded_tulou_triangles():
    """Export and reload exploded Hakka Tulou gallery column + radial girder + ring sill + rail post + pin."""
    jpath = OUT / 'fujian_chengqilou_joinery.glb'

    def _joint_builder():
        for role, m in tulou.tulou_radial_gallery_joint():
            mm = m.copy()
            if role == 'radial_beam':
                mm.apply_translation([0.0, 0.0, 0.45])
            elif role == 'pin':
                mm.apply_translation([0.36, 0.0, 0.45])
            elif role == 'ring_beam':
                mm.apply_translation([0.48, 0.35, 0.0])
            elif role == 'rail_post':
                mm.apply_translation([0.0, 0.45, 0.45])
            yield role, mm

    export(jpath, _joint_builder)
    tri, rgb, _ = reload_glb(jpath)
    return tri, rgb


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    name = 'fujian_chengqilou'
    path = OUT / f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path, tulou.members)
    tri, rgb, roles = reload_glb(path)
    j_tri, j_rgb = _exploded_tulou_triangles()

    views = [
        ('exterior', [-0.52, 0.56, -0.88], [0.0, 7.5, 0.0], 62.0, None),
        ('interior', [-0.42, 0.42, -1.0], [0.0, 6.2, 4.0], 42.0, (2, -1.5)),
        ('section', [0.0, 0.0, -1.0], [0.0, 8.2, 0.0], 58.0, (2, 0.0)),
        ('joinery', [0.68, 0.28, 0.80], [0.15, 1.55, 0.25], 4.8, None),
    ]

    def filters(i):
        if i == 1:
            # Cutaway straight into the 4 concentric nested Hakka Tulou rings: 4-story circular
            # China-fir veranda galleries, glowing red lanterns & central Zutang Ancestral Hall!
            cent = tri.mean(1)
            return (
                (cent[:, 2] > -1.5)
                & ~((cent[:, 1] > 6.0) & (np.hypot(cent[:, 0], cent[:, 2]) < 3.0))
                & ~np.isin(roles, ['tile', 'tileDark', 'ridge', 'ground'])
            )
        return np.ones(len(tri), bool)

    render_sheet(name, tri, rgb, views, filters, extra_panels={3: (j_tri, j_rgb)})


if __name__ == '__main__':
    main()
