"""python -m scripts.tenshukaku_plates [--reload]"""
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from core.architecture.tenshukaku import members
from .castle_plates import view

OUT = Path('build/apprenticeship/timber-monuments-showcase')
COLORS = dict(ishi='877f72', sangi='b4a693', cellar='61584b', threshold='a3947c', approach='bcafa0',
              apron='fff9e8', cheek='fff9e8', hood='344457', plaster='fff9e8', gable='fff9e8', uppergable='fff9e8', kawara='48576a', cap='344457',
              ridge='283748', shachi='eeb64f', renji='332728', sill='492c1d', fascia='ded5ba',
              kusabi='ffb440', shinbashira='d39353', board='c18a58', tread='ebb679', nuki='ab502c')


def export(path, builder=members, *, emission=None):
    scene = trimesh.Scene()
    materials, instances = {}, {}
    for i, (role, mesh) in enumerate(builder()):
        color = COLORS.get(role, '76422c')
        if role in ('ishi', 'kawara'):
            shift = (i*17%19)-9 if role == 'ishi' else i*13%9-4
            color = bytes(c+shift for c in bytes.fromhex(color)).hex()
        if color not in materials:
            materials[color] = trimesh.visual.material.PBRMaterial(
                baseColorFactor=list(bytes.fromhex(color+'ff')), metallicFactor=0., roughnessFactor=.84)
        if emission and role in emission:
            materials[color].emissiveFactor = emission[role]
        mesh.visual = trimesh.visual.TextureVisuals(material=materials[color])
        name = f'{path.stem}.{role}.{i}'
        # Share identical stock in GLB without welding independent members.
        origin = mesh.vertices[0].copy()
        mesh.apply_translation(-origin)
        signature = (color, mesh.vertices.round(7).tobytes(), mesh.faces.tobytes())
        transform = trimesh.transformations.translation_matrix(origin)
        if signature in instances:
            scene.graph.update(frame_to=name, matrix=transform, geometry=instances[signature])
        else:
            instances[signature] = name
            scene.add_geometry(mesh, node_name=name, geom_name=name, transform=transform)
    scene.export(path)


def reload(path):
    scene = trimesh.load_scene(path, process=False)
    triangles, colors, roles = [], [], []
    verified = set()
    for node in scene.graph.nodes_geometry:
        matrix, key = scene.graph[node]
        m = scene.geometry[key]
        if key not in verified:
            assert m.is_volume, node
            verified.add(key)
        triangles.append(trimesh.transform_points(m.vertices, matrix)[m.faces])
        colors.extend([m.visual.material.main_color[:3]]*len(m.faces))
        roles.extend([node.split('.')[1]]*len(m.faces))
    tri = np.concatenate(triangles)
    normals = trimesh.triangles.normals(tri)[0]
    rgb = np.array(colors)*(.58+.5*np.maximum(0, normals @ [-.55, .72, -.42]))[:, None]
    print(len(triangles), 'solid members;', len(tri), 'triangles')
    return tri, rgb, np.array(roles)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    from core.architecture import renritsu
    linked = '--linked' in sys.argv
    name = 'renritsu' if linked else 'tenshu'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path, renritsu.members if linked else members)
    tri, rgb, roles = reload(path)
    views = [
            ('exterior', [1, .85, -.69], [19, 9, 16], 93, None),
            ('interior', [.5, .92, -1], [32, 9, 0], 27, (2, -3.6)),
            ('section', [0, 0, -1], [19, 14, 0], 68, (2, 0)),
            ('joinery', [.55, .34, -1], [10.4, 9.97, -2], 1.85, None)] if linked else [
            ('exterior', [-.59, .38, -1], [0, 14, 0], 46, None),
            ('interior', [-.72, .54, -1], [0, 10, 0], 17, (2, -3.4)),
            ('section', [-1, 0, 0], [0, 15, 0], 38, (0, -.82)),
            ('joinery', [1, .32, -.57], [10, 9.95, -8], 2.1, None)]
    def filters(i):
        keep = np.ones(len(tri), bool)
        if i == 1:
            keep = ((tri[:, :, 1].max(1)<14.18) | (roles=='shinbashira')) & ~np.isin(roles, ['plaster','kawara','taruki','renji','fascia','sill','cap','gable','barge'])
        if i == 3:
            keep = np.isin(roles, ['hashira','nuki','kusabi','keta','masu','hijiki']) & (tri[:, :, 2].max(1)<(-1.7 if linked else -7))
        return keep

    compare(name, tri, rgb, views, filters)


def compare(name, tri, rgb, views, filters):
    sheet = Image.new('RGB', (1200, 1260), '#222b36')
    for i, (label, eye, center, span, cut) in enumerate(views):
        keep = filters(i)
        image = view(tri[keep], rgb[keep], eye, center, span, (1200, 1200), cut)
        image.save(OUT/f'{name}-{label}.png')
        x, y = i%2*600, i//2*630
        sheet.paste(image.resize((600, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+15, y+604), f'0{i+1}    /    {name.upper()}     {label.upper()}', font_size=16)
    sheet.save(OUT/f'{name}.png')


if __name__ == '__main__':
    main()
