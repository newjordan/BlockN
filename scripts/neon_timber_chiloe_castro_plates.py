"""Export GLB & reloaded-GLB 4-panel architectural plate sheet for Iglesia San Francisco de Castro (Chiloe).

Run: python -m scripts.neon_timber_chiloe_castro_plates [--reload]
"""
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from core.architecture import neon_timber_chiloe_castro as castro
from .castle_plates import view

OUT = Path('build/neon-showcase/world-timber')

COLORS = dict(
    ground='6c7d5c',
    stone='6e6c68',
    stoneLight='8f8c86',
    yellow='e6b82e',
    yellowDark='cf9f21',
    violet='5c386e',
    roof='b3472b',
    roofDark='94371f',
    alerce='ba874c',
    alerceLight='cf9b5d',
    coigue='704728',
    truss='8f6338',
    cuaderna_a='9c6734',
    cuaderna_b='b87d42',
    trunnel='422613',
    strut='85562b',
    glass='426b8c',
    gold='f0c441',
)


def export(path, builder):
    scene = trimesh.Scene()
    materials, instances = {}, {}
    for i, (role, mesh) in enumerate(builder()):
        color = COLORS.get(role, 'ba874c')
        if role in ('roof', 'roofDark', 'alerce', 'alerceLight', 'yellow'):
            shift = (i * 11 % 11) - 5
            color = bytes(max(0, min(255, c + shift)) for c in bytes.fromhex(color)).hex()
        if color not in materials:
            materials[color] = trimesh.visual.material.PBRMaterial(
                baseColorFactor=list(bytes.fromhex(color + 'ff')),
                metallicFactor=0.35 if role == 'gold' else 0.0,
                roughnessFactor=0.42 if role in ('gold', 'glass') else 0.78,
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


def _exploded_cuaderna_triangles():
    """Export and reload exploded Chilote shipwright column + wall-plate + scarfed cuaderna hull-rib + trunnels."""
    jpath = OUT / 'chiloe_castro_joinery.glb'

    def _joint_builder():
        for role, m in castro.chiloe_shipwright_cuaderna_joint():
            mm = m.copy()
            if role == 'alerce':
                mm.apply_translation([0.0, 0.42, 0.0])
            elif role == 'cuaderna_a':
                mm.apply_translation([0.0, 0.85, -0.42])
            elif role == 'cuaderna_b':
                mm.apply_translation([0.14, 1.00, 0.44])
            elif role == 'trunnel':
                mm.apply_translation([0.08, 0.92, 0.96])
            elif role == 'strut':
                mm.apply_translation([-0.52, 0.18, 0.0])
            yield role, mm

    export(jpath, _joint_builder)
    tri, rgb, _ = reload_glb(jpath)
    return tri, rgb


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    name = 'chiloe_castro'
    path = OUT / f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path, castro.members)
    tri, rgb, roles = reload_glb(path)
    j_tri, j_rgb = _exploded_cuaderna_triangles()

    views = [
        ('exterior', [-0.62, 0.26, -1.0], [0.0, 18.5, -1.5], 54.0, None),
        ('interior', [-0.28, 0.26, -1.0], [0.0, 7.2, 5.2], 21.5, (2, -9.5)),
        ('section', [-1.0, 0.0, 0.0], [0.0, 19.5, -1.0], 48.0, (0, 0.0)),
        ('joinery', [0.46, 0.28, 0.92], [0.05, 2.08, 0.12], 5.0, None),
    ]

    def filters(i):
        if i == 1:
            # Cutaway straight down the varnished alerce 3-aisle nave showing the inverted
            # ship-hull cuaderna rib vault, nave arcades, pews & gilded high altar retablo!
            cent = tri.mean(1)
            return (
                (cent[:, 2] > -10.0)
                & (cent[:, 1] < 15.5)
                & ~np.isin(roles, ['roof', 'roofDark', 'truss', 'ground'])
            )
        return np.ones(len(tri), bool)

    render_sheet(name, tri, rgb, views, filters, extra_panels={3: (j_tri, j_rgb)})


if __name__ == '__main__':
    main()
