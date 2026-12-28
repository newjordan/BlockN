"""Export GLB & reloaded-GLB 4-panel architectural plate sheet for Thailand Sanctuary of Truth (Prasat Sajjatham).

Run: python -m scripts.neon_timber_bangkok_sanctuary_plates [--reload]
"""
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from core.architecture import neon_timber_bangkok_sanctuary as truth
from .castle_plates import view

OUT = Path('build/neon-showcase/world-timber')

COLORS = dict(
    ground='687856',
    stone='7d7a73',
    stoneLight='9e9a92',
    teak='8a5d3b',
    teakWarm='9e6d47',
    teakDark='5e3c23',
    teakLight='b88656',
    column='784e2f',
    beam_x='8f603c',
    beam_z='754b2c',
    wedge='cc985e',
    spire_post='b07e4d',
    roof='69472e',
    roofDark='4f3420',
)


def export(path, builder):
    scene = trimesh.Scene()
    materials, instances = {}, {}
    for i, (role, mesh) in enumerate(builder()):
        color = COLORS.get(role, '8a5d3b')
        if role in ('roof', 'roofDark', 'teak', 'teakWarm', 'teakLight'):
            shift = (i * 11 % 11) - 5
            color = bytes(max(0, min(255, c + shift)) for c in bytes.fromhex(color)).hex()
        if color not in materials:
            materials[color] = trimesh.visual.material.PBRMaterial(
                baseColorFactor=list(bytes.fromhex(color + 'ff')),
                metallicFactor=0.05 if role == 'teakLight' else 0.0,
                roughnessFactor=0.78,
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


def _exploded_thai_teak_triangles():
    """Export and reload exploded Thai nail-free carved teak column + dovetail beam_x + beam_z + wedges + spire."""
    jpath = OUT / 'bangkok_sanctuary_joinery.glb'

    def _joint_builder():
        for role, m in truth.thai_teak_dovetail_tenon_joint():
            mm = m.copy()
            if role == 'beam_x':
                mm.apply_translation([0.55, 0.0, 0.0])
            elif role == 'wedge':
                mm.apply_translation([0.28 if mm.centroid[0] > 0 else -0.28, 0.32, 0.0])
            elif role == 'beam_z':
                mm.apply_translation([0.0, 0.45, 0.0])
            elif role == 'spire_post':
                mm.apply_translation([0.0, 0.92, 0.0])
            yield role, mm

    export(jpath, _joint_builder)
    tri, rgb, _ = reload_glb(jpath)
    return tri, rgb


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    name = 'bangkok_sanctuary'
    path = OUT / f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path, truth.members)
    tri, rgb, roles = reload_glb(path)
    j_tri, j_rgb = _exploded_thai_teak_triangles()

    views = [
        ('exterior', [-0.62, 0.28, -1.0], [0.0, 18.8, 0.0], 54.0, None),
        ('interior', [-0.46, 0.28, -1.0], [0.0, 8.6, 0.0], 24.0, (2, -5.8)),
        ('section', [-1.0, 0.0, 0.0], [0.0, 20.0, 0.0], 48.0, (0, 0.0)),
        ('joinery', [0.64, 0.28, 0.84], [0.15, 1.85, 0.0], 5.2, None),
    ]

    def filters(i):
        if i == 1:
            # Cutaway straight into the soaring carved all-teak cathedral crossing: 4 colossal bundled
            # piers, pointed wooden crossing arches & central elevated Busabok lotus sanctuary pavilion!
            cent = tri.mean(1)
            return (
                (cent[:, 2] > -6.0)
                & (cent[:, 1] < 17.5)
                & (np.abs(cent[:, 0]) < 11.5)
                & (cent[:, 2] < 11.5)
                & ~np.isin(roles, ['roof', 'roofDark', 'ground'])
            )
        return np.ones(len(tri), bool)

    render_sheet(name, tri, rgb, views, filters, extra_panels={3: (j_tri, j_rgb)})


if __name__ == '__main__':
    main()
