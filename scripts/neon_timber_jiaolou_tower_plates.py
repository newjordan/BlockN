"""Export GLB & reloaded-GLB 4-panel architectural plate sheet for Forbidden City Jiao Lou.

Run: python -m scripts.neon_timber_jiaolou_tower_plates [--reload]
"""
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from core.architecture import neon_timber_jiaolou_tower as jiaolou
from .castle_plates import view

OUT = Path('build/neon-showcase/world-timber')

COLORS = dict(
    moat='3e627a',
    granite='9e988e',
    brick='787570',
    brickDark='615f5b',
    marble='ece6d8',
    marbleLight='f7f2e6',
    column='a82320',
    beam='96201d',
    screen='8f221d',
    paper='e6dec8',
    board='b88450',
    stringer='8a4c28',
    frieze='1f5e7a',
    green='1d6e58',
    dou='1c7c66',
    gong='29688a',
    qiao='c94624',
    ang='e09b2d',
    shuatou='1e6858',
    sheng='d68d2a',
    yellow='e8a923',
    yellowDeep='d49218',
    roll='f2be3d',
    ridge='c47e14',
    rafter='b53424',
    gold='f5c43b',
)


def export(path, builder):
    scene = trimesh.Scene()
    materials, instances = {}, {}
    for i, (role, mesh) in enumerate(builder()):
        color = COLORS.get(role, '8f653e')
        if role in ('yellow', 'yellowDeep', 'brick', 'brickDark'):
            shift = (i * 11 % 11) - 5
            color = bytes(max(0, min(255, c + shift)) for c in bytes.fromhex(color)).hex()
        if color not in materials:
            materials[color] = trimesh.visual.material.PBRMaterial(
                baseColorFactor=list(bytes.fromhex(color + 'ff')),
                metallicFactor=0.14 if role in ('gold', 'yellow', 'roll') else 0.0,
                roughnessFactor=0.45 if role in ('yellow', 'yellowDeep', 'roll', 'gold') else 0.84,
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


def _exploded_dougong_triangles():
    """Export and reload exploded 5-piece interlocking Qing dougong bracket cluster."""
    jpath = OUT / 'jiaolou_tower_joinery.glb'

    def _joint_builder():
        # Explode vertically so cross-lap notches in ludou, nigong, huagong, ang & shuatou read cleanly
        offsets = {
            'dou': 0.0,
            'gong': 0.24,
            'qiao': 0.56,
            'shuatou': 0.88,
            'ang': 1.18,
            'sheng': 0.96,
        }
        # Include short crimson column capital shaft underneath for structural context
        yield 'column', jiaolou.cylinder_y(0.24, -0.55, 0.0, sections=16)
        for idx, (role, m) in enumerate(jiaolou.dougong_cluster(scale=1.0)):
            dy = offsets[role]
            if role == 'sheng':
                # First two sheng sit on nigong, next two on shuatou, last on huagong nose
                y_min = m.bounds[0, 1]
                if y_min < 0.45:
                    dy = 0.42
                elif y_min < 0.60:
                    dy = 0.74
                else:
                    dy = 1.08
            yield role, m.copy().apply_translation([0.0, dy, 0.0])

    export(jpath, _joint_builder)
    tri, rgb, _ = reload_glb(jpath)
    return tri, rgb


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    name = 'jiaolou_tower'
    path = OUT / f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path, jiaolou.members)
    tri, rgb, roles = reload_glb(path)
    j_tri, j_rgb = _exploded_dougong_triangles()

    views = [
        ('exterior', [-0.78, 0.36, -1.0], [0.8, 14.2, 0.8], 33.0, None),
        ('interior', [-0.55, 0.32, -1.0], [0.0, 15.2, 0.5], 16.2, (2, -3.5)),
        ('section', [-1.0, 0.0, 0.0], [0.0, 14.2, 0.0], 32.0, (0, 0.0)),
        ('joinery', [0.76, 0.38, 0.84], [0.0, 0.82, 0.15], 3.15, None),
    ]

    def filters(i):
        if i == 1:
            cent = tri.mean(1)
            r_xz = np.hypot(cent[:, 0], cent[:, 2])
            # Keep only interior timber frame, 9 beams, 18 columns, dougong, zaojing coffer & stair
            is_roof_ornament = (roles == 'gold') & (cent[:, 1] > 15.4) & (r_xz > 3.5)
            is_roof_fascia = (roles == 'green') & (r_xz > 6.6)
            return (
                (cent[:, 1] >= jiaolou.PODIUM_TOP - 0.5)
                & (cent[:, 1] < 21.5)
                & (cent[:, 2] > -6.8)
                & (np.abs(cent[:, 0]) < 7.2)
                & ~is_roof_ornament
                & ~is_roof_fascia
                & ~np.isin(roles, ['yellow', 'yellowDeep', 'roll', 'ridge', 'moat', 'brick', 'brickDark', 'granite', 'paper', 'screen'])
            )
        return np.ones(len(tri), bool)

    render_sheet(name, tri, rgb, views, filters, extra_panels={3: (j_tri, j_rgb)})


if __name__ == '__main__':
    main()
