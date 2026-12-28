"""python -m scripts.azekura_plates [--reload]; preserve logs-before.glb."""
import sys

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.azekura import PRODUCT, WALL
from core.architecture.io import export_mesh_artifact
from .castle_plates import geometry, view
from .pagoda_plates import OUT


def bearings(path):
    """Pair square horizontal notch beds on perpendicular solids in world space."""
    scene = trimesh.load_scene(path, process=False)
    beds = {}
    count = 0
    for node in scene.graph.nodes_geometry:
        if '.log.' not in node:
            continue
        matrix, key = scene.graph[node]
        raw = scene.geometry[key]
        mesh = trimesh.Trimesh(trimesh.transform_points(raw.vertices, matrix), raw.faces)
        assert mesh.is_volume and mesh.euler_number == 2
        count += 1
        mask = np.all(np.isclose(mesh.triangles[:,:,1], mesh.bounds[:,1].mean(), atol=1e-6), axis=1)
        ends = 0
        along = mesh.extents.argmax()
        for side in (-1, 1):
            ids = mask & (mesh.triangles_center[:,along]*side > 0)
            if not ids.any():
                continue
            ends += 1
            assert np.isclose(mesh.area_faces[ids].sum(), WALL**2, atol=1e-6)
            normal = mesh.face_normals[ids,1]
            assert np.allclose(normal, normal[0])
            center = mesh.triangles[ids].mean(axis=(0,1))
            beds.setdefault(tuple(center.round(4)), []).append((along, round(normal[0])))
        assert ends == (1 if mesh.bounds[0,0]*mesh.bounds[1,0] > 0 and along == 0 else 2)
    for pair in beds.values():
        assert sorted(pair) in ([(0,1),(2,-1)], [(0,-1),(2,1)])
    assert count and beds
    return count, len(beds)


def compare():
    plate = Image.new('RGB', (1200, 1700), '#282832')
    for col, name in enumerate(('logs-before', 'logs')):
        path = OUT / f'{name}.glb'
        tri, rgb, boxes = geometry(path)
        print(name, len(boxes), 'members;', len(tri), 'faces')
        if col:
            print('solid logs, paired beds:', bearings(path))
        frame, color, _ = geometry(path, ('tile', 'gable', 'rafter'))
        views = [
            ('exterior', view(tri, rgb, [.7,.33,-1], [0,3.2,0], 14, (1200,780))),
            ('interior', view(frame, color, [.45,.58,-1], [0,2.8,1], 11, (1200,780), (2,-1))),
            ('section', view(tri, rgb, [0,.04,-1], [0,3.2,0], 12, (1200,780), (2,0))),
            ('joint', view(frame, color, [1,.51,-.72], [2.66,2.4,-3.36], 2, (1200,780))),
        ]
        for row, (label, image) in enumerate(views):
            image.save(OUT / f'{name}-{label}.png')
            x, y = col*600, row*425
            plate.paste(image.resize((600,390), Image.Resampling.LANCZOS), (x,y))
            ImageDraw.Draw(plate).text((x+12,y+398), f'{name} / {label}', font_size=18)
    plate.save(OUT / 'logs.png')


if __name__ == '__main__':
    if '--reload' not in sys.argv:
        result = build(BuildRequest(product=PRODUCT, seed=17))
        assert result.quality.status == 'pass'
        export_mesh_artifact(result.scene, OUT / 'logs.glb')
    compare()
