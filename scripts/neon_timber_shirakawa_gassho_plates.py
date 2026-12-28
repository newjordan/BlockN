"""Export GLB & reloaded-GLB 4-panel architectural plate sheet for Shirakawa-go Wada-ke Gassho Mansion.

Run: python -m scripts.neon_timber_shirakawa_gassho_plates [--reload]
"""
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from core.architecture import neon_timber_shirakawa_gassho as gassho
from .castle_plates import view

OUT = Path('build/neon-showcase/world-timber')

COLORS = dict(
    ground='687857',
    stone='6e6c67',
    stoneLight='8f8d87',
    cedar='6e482b',
    cedarDark='3b2617',
    chonabari='52341e',
    hari='825734',
    munagi='734a2a',
    rafter_l='8a5e39',
    rafter_r='9e6e44',
    neso='ba9356',
    kusabi='472b16',
    shoji='f2ece0',
    tatami='b8ad74',
    ember='d94a26',
    thatch='9c855d',
    thatchDark='7d6947',
)


def export(path, builder):
    scene = trimesh.Scene()
    materials, instances = {}, {}
    for i, (role, mesh) in enumerate(builder()):
        color = COLORS.get(role, '8a5e39')
        if role in ('thatch', 'thatchDark', 'stone', 'cedar'):
            shift = (i * 11 % 13) - 6
            color = bytes(max(0, min(255, c + shift)) for c in bytes.fromhex(color)).hex()
        if color not in materials:
            materials[color] = trimesh.visual.material.PBRMaterial(
                baseColorFactor=list(bytes.fromhex(color + 'ff')),
                metallicFactor=0.0,
                roughnessFactor=0.90 if role in ('thatch', 'thatchDark', 'ground') else 0.78,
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


def _exploded_gassho_triangles():
    """Export and reload exploded Shirakawa-go scissor rafters + munagi ridgepole + collar tie + neso + kusabi."""
    jpath = OUT / 'shirakawa_gassho_joinery.glb'

    def _joint_builder():
        for role, m in gassho.gassho_neso_scissor_joint():
            mm = m.copy()
            if role == 'rafter_l':
                mm.apply_translation([0.0, 0.0, -0.34])
            elif role == 'rafter_r':
                mm.apply_translation([0.0, 0.0, 0.34])
            elif role == 'munagi':
                mm.apply_translation([0.0, 0.56, 0.0])
            elif role == 'hari':
                mm.apply_translation([0.0, -0.36, 0.0])
            elif role == 'neso':
                mm.apply_translation([0.0, 0.0, 0.80 if mm.centroid[2] > 0 else -0.80])
            elif role == 'kusabi':
                mm.apply_translation([0.0, 0.0, 1.25])
            yield role, mm

    export(jpath, _joint_builder)
    tri, rgb, _ = reload_glb(jpath)
    return tri, rgb


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    name = 'shirakawa_gassho'
    path = OUT / f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path, gassho.members)
    tri, rgb, roles = reload_glb(path)
    j_tri, j_rgb = _exploded_gassho_triangles()

    views = [
        ('exterior', [-0.66, 0.28, -1.0], [0.0, 7.6, 0.0], 34.0, None),
        ('interior', [-0.36, 0.28, -1.0], [0.0, 6.2, 2.2], 21.0, (2, -7.2)),
        ('section', [0.0, 0.0, -1.0], [0.0, 7.8, 0.0], 23.0, (2, -1.2)),
        ('joinery', [0.58, 0.28, 0.86], [0.0, 1.48, 0.08], 4.2, None),
    ]

    def filters(i):
        if i == 1:
            # Cutaway straight into the 4-story Gassho-zukuri timber frame: glowing sunken irori hearth,
            # curved chonabari knee-beams, 3 slatted silkworm attic floors, ladders & scissor trusses!
            cent = tri.mean(1)
            return (
                (cent[:, 2] > -7.2)
                & ~np.isin(roles, ['thatch', 'thatchDark', 'ground'])
            )
        return np.ones(len(tri), bool)

    render_sheet(name, tri, rgb, views, filters, extra_panels={3: (j_tri, j_rgb)})


if __name__ == '__main__':
    main()
