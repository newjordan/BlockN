"""Export GLB & reloaded-GLB 4-panel architectural plate sheet for Swiss Grubenmann Viaduct.

Run: python -m scripts.neon_timber_grubenmann_bridge_plates [--reload]
"""
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from core.architecture import neon_timber_grubenmann_bridge as bridge
from .castle_plates import view

OUT = Path('build/neon-showcase/world-timber')

COLORS = dict(
    river='366b7d',
    rock='706e69',
    rockDark='595854',
    ashlar='b8b0a0',
    ashlarDark='9e9788',
    granite='8d887e',
    paving='a8a192',
    archrib='b57b42',
    archribAlt='9c6633',
    heel='b87a3d',
    toe='915c2c',
    chord='87562c',
    strut='a36c39',
    hanger='7d4e27',
    plate='8a5a30',
    transom='6e4422',
    joist='946235',
    board='c49664',
    boardAlt='b38556',
    tie='8f5d32',
    king='996638',
    rafter='a16f3f',
    windbrace='ad7947',
    cladding='7a5334',
    claddingDark='614027',
    shake='6e5340',
    larch='82634c',
    shakeDark='574031',
    ridge='473428',
    iron='353a42',
    bolt='4f5661',
    key='e8b74c',
)


def export(path, builder):
    scene = trimesh.Scene()
    materials, instances = {}, {}
    for i, (role, mesh) in enumerate(builder()):
        color = COLORS.get(role, '8f653e')
        if role in ('shake', 'larch', 'shakeDark', 'ashlar', 'rock'):
            shift = (i * 13 % 11) - 5
            color = bytes(max(0, min(255, c + shift)) for c in bytes.fromhex(color)).hex()
        if color not in materials:
            materials[color] = trimesh.visual.material.PBRMaterial(
                baseColorFactor=list(bytes.fromhex(color + 'ff')),
                metallicFactor=0.35 if role in ('iron', 'bolt') else 0.0,
                roughnessFactor=0.48 if role in ('iron', 'bolt', 'river') else 0.85,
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


def _exploded_verzahnung_triangles():
    """Export and reload exploded Grubenmann Verzahnung sawtooth arch + hanger + iron strap + wedges."""
    jpath = OUT / 'grubenmann_bridge_joinery.glb'

    def _joint_builder():
        h_idx = 0
        s_idx = 0
        k_idx = 0
        for role, m in bridge.verzahnung_arch_joint():
            mm = m.copy()
            if role == 'heel':
                mm.apply_translation([0.0, -0.32, 0.0])
            elif role == 'toe':
                mm.apply_translation([0.0, 0.32, 0.0])
            elif role == 'hanger':
                dz = -0.58 if h_idx == 0 else 0.58
                h_idx += 1
                mm.apply_translation([0.0, 0.0, dz])
            elif role == 'iron':
                dy = 0.72 if s_idx == 0 else -0.62
                s_idx += 1
                mm.apply_translation([0.0, dy, 0.0])
            elif role == 'bolt':
                mm.apply_translation([0.0, 0.0, -1.05])
            elif role == 'key':
                dz = -0.22 if k_idx == 0 else 0.22
                k_idx += 1
                mm.apply_translation([0.0, 0.96, dz])
            yield role, mm

    export(jpath, _joint_builder)
    tri, rgb, _ = reload_glb(jpath)
    return tri, rgb


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    name = 'grubenmann_bridge'
    path = OUT / f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path, bridge.members)
    tri, rgb, roles = reload_glb(path)
    j_tri, j_rgb = _exploded_verzahnung_triangles()

    views = [
        ('exterior', [-0.52, 0.34, -1.0], [0.0, 0.8, 0.0], 68.0, None),
        ('interior', [-0.94, 0.16, -0.34], [2.0, 3.6, 0.0], 17.5, (0, -21.0)),
        ('section', [0.0, 0.0, -1.0], [0.0, 0.8, 0.0], 68.0, (2, 0.0)),
        ('joinery', [0.46, 0.34, -1.0], [0.0, 0.05, 0.0], 5.6, None),
    ]

    def filters(i):
        if i == 1:
            # Interior carriageway tunnel looking along the 54m laminated arch trusses & overhead wind-bracing
            return ~np.isin(roles, ['shake', 'larch', 'shakeDark', 'ridge', 'rafter', 'cladding', 'claddingDark', 'river', 'rock', 'rockDark'])
        if i == 2:
            # Longitudinal structural elevation/section cut straight down the carriageway centerline Z=0!
            cent = tri.mean(1)
            return cent[:, 2] >= -0.2
        return np.ones(len(tri), bool)

    render_sheet(name, tri, rgb, views, filters, extra_panels={3: (j_tri, j_rgb)})


if __name__ == '__main__':
    main()
