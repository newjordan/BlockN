"""Export GLB & reloaded-GLB 4-panel architectural plate sheet for Kyoto Kiyomizu-dera Cliffside Temple.

Run: python -m scripts.neon_timber_kyoto_kiyomizu_plates [--reload]
"""
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from core.architecture import neon_timber_kyoto_kiyomizu as kiyomizu
from .castle_plates import view

OUT = Path('build/neon-showcase/world-timber')

COLORS = dict(
    ravine='4b5e3e',
    cliffRock='696762',
    cliffMoss='556e46',
    stone='7d7a73',
    mapleRed='b83823',
    mapleGold='d9872b',
    pillar='6e472b',
    nuki_x='855836',
    nuki_z='996740',
    wedge='c99852',
    joist='7a5031',
    cypressFloor='a67a50',
    cypressWarm='946a43',
    vermilion='a63121',
    plaster='f0ebe0',
    bark='4a3b30',
    barkDark='332820',
    gold='f0c03e',
)


def export(path, builder):
    scene = trimesh.Scene()
    materials, instances = {}, {}
    for i, (role, mesh) in enumerate(builder()):
        color = COLORS.get(role, '6e472b')
        if role in ('bark', 'barkDark', 'cliffRock', 'cliffMoss', 'mapleRed', 'mapleGold'):
            shift = (i * 11 % 11) - 5
            color = bytes(max(0, min(255, c + shift)) for c in bytes.fromhex(color)).hex()
        if color not in materials:
            materials[color] = trimesh.visual.material.PBRMaterial(
                baseColorFactor=list(bytes.fromhex(color + 'ff')),
                metallicFactor=0.55 if role == 'gold' else 0.0,
                roughnessFactor=0.32 if role == 'gold' else 0.85,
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


def _exploded_kakezukuri_triangles():
    """Export and reload exploded Kiyomizu-dera Kakezukuri pillar + dual orthogonal nuki + wedges + stage joist."""
    jpath = OUT / 'kyoto_kiyomizu_joinery.glb'

    def _joint_builder():
        for role, m in kiyomizu.kakezukuri_nuki_kusabi_joint():
            mm = m.copy()
            if role == 'nuki_x':
                mm.apply_translation([0.55, 0.0, 0.0])
            elif role == 'nuki_z':
                mm.apply_translation([0.0, 0.0, 0.55])
            elif role == 'wedge':
                if abs(mm.centroid[0]) > 0.1:
                    mm.apply_translation([0.28 if mm.centroid[0] > 0 else -0.28, 0.25, 0.0])
                else:
                    mm.apply_translation([0.0, 0.25, 0.28 if mm.centroid[2] > 0 else -0.28])
            elif role == 'joist':
                mm.apply_translation([0.0, 0.52, 0.0])
            yield role, mm

    export(jpath, _joint_builder)
    tri, rgb, _ = reload_glb(jpath)
    return tri, rgb


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    name = 'kyoto_kiyomizu'
    path = OUT / f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path, kiyomizu.members)
    tri, rgb, roles = reload_glb(path)
    j_tri, j_rgb = _exploded_kakezukuri_triangles()

    views = [
        ('exterior', [-0.66, 0.26, -1.0], [0.0, 13.0, 0.0], 46.0, None),
        ('interior', [-0.48, 0.24, -1.0], [0.0, 12.2, 0.0], 28.0, None),
        ('section', [-1.0, 0.0, 0.0], [0.0, 13.5, 0.0], 38.0, (0, 0.0)),
        ('joinery', [0.68, 0.28, 0.78], [0.15, 1.55, 0.15], 4.8, None),
    ]

    def filters(i):
        if i == 1:
            # Cutaway revealing the colossal 13m nail-free Kakezukuri keyaki lattice scaffold,
            # cantilevered cypress viewing stage & inner golden Eleven-Headed Kannon shrine!
            cent = tri.mean(1)
            return (
                (cent[:, 1] < 24.0)
                & ~np.isin(roles, ['bark', 'barkDark', 'ravine', 'mapleRed', 'mapleGold'])
            )
        return np.ones(len(tri), bool)

    render_sheet(name, tri, rgb, views, filters, extra_panels={3: (j_tri, j_rgb)})


if __name__ == '__main__':
    main()
