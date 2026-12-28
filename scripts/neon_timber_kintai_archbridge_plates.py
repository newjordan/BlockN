"""Export GLB & reloaded-GLB 4-panel architectural plate sheet for Iwakuni Kintaikyo Bridge.

Run: python -m scripts.neon_timber_kintai_archbridge_plates [--reload]
"""
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from core.architecture import neon_timber_kintai_archbridge as kintai
from .castle_plates import view

OUT = Path('build/neon-showcase/world-timber')

COLORS = dict(
    river='467a8c',
    bank='b8ae99',
    stone='948e82',
    stoneLight='aba598',
    stoneCap='c2bcb0',
    ketaLo='8f5d34',
    ketaMid='a67142',
    ketaHi='b8824f',
    kuraki='734724',
    brace='875731',
    tread='cfa16d',
    board='bf915e',
    rail='9c6a3e',
    railPost='80522c',
    iron='323740',
    kusabi='ebb946',
    gold='f0c243',
)


def export(path, builder):
    scene = trimesh.Scene()
    materials, instances = {}, {}
    for i, (role, mesh) in enumerate(builder()):
        color = COLORS.get(role, '8f653e')
        if role in ('stone', 'stoneLight', 'tread', 'board'):
            shift = (i * 11 % 11) - 5
            color = bytes(max(0, min(255, c + shift)) for c in bytes.fromhex(color)).hex()
        if color not in materials:
            materials[color] = trimesh.visual.material.PBRMaterial(
                baseColorFactor=list(bytes.fromhex(color + 'ff')),
                metallicFactor=0.32 if role in ('gold', 'iron') else 0.0,
                roughnessFactor=0.45 if role in ('gold', 'iron', 'river') else 0.85,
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


def _exploded_rib_joint_triangles():
    """Export and reload exploded Kintaikyo 3-layer staggered cypress arch rib + kuraki + iron kanagu."""
    jpath = OUT / 'kintai_archbridge_joinery.glb'

    def _joint_builder():
        k_idx = 0
        for role, m in kintai.kintai_arch_rib_joint():
            mm = m.copy()
            if role == 'ketaLo':
                mm.apply_translation([0.0, -0.42, 0.0])
            elif role == 'ketaMid':
                pass
            elif role == 'ketaHi':
                mm.apply_translation([0.0, 0.44, 0.0])
            elif role == 'kuraki':
                mm.apply_translation([0.0, 0.22, -0.45])
            elif role == 'iron':
                # Slide the complete forged iron clamping hoop slightly along +X so it reads cleanly
                mm.apply_translation([0.45, 0.02, 0.0])
            elif role == 'kusabi':
                dz = -0.18 if k_idx == 0 else 0.18
                k_idx += 1
                mm.apply_translation([0.45, 0.56, dz])
            yield role, mm

    export(jpath, _joint_builder)
    tri, rgb, _ = reload_glb(jpath)
    return tri, rgb


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    name = 'kintai_archbridge'
    path = OUT / f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path, kintai.members)
    tri, rgb, roles = reload_glb(path)
    j_tri, j_rgb = _exploded_rib_joint_triangles()

    views = [
        ('exterior', [-0.90, 0.32, -0.55], [0.0, 2.4, 0.0], 112.0, None),
        ('interior', [-0.72, -0.26, -1.0], [0.0, 5.2, 0.0], 29.0, None),
        ('section', [0.0, 0.0, -1.0], [0.0, 3.4, 0.0], 46.0, (2, 0.0)),
        ('joinery', [0.46, 0.38, -1.0], [0.2, 0.15, 0.0], 5.0, None),
    ]

    def filters(i):
        if i == 1:
            # Dramatic upward soffit & cutaway view of the central 35m nail-free segmented timber vault!
            cent = tri.mean(1)
            return (
                (np.abs(cent[:, 0]) < 21.5)
                & ~np.isin(roles, ['river', 'bank', 'tread', 'board'])
            )
        if i == 2:
            # True center-cut longitudinal elevation across the 3 central arches & 4 boat-prow granite piers
            cent = tri.mean(1)
            return cent[:, 2] >= -0.2
        return np.ones(len(tri), bool)

    render_sheet(name, tri, rgb, views, filters, extra_panels={3: (j_tri, j_rgb)})


if __name__ == '__main__':
    main()
