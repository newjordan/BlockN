"""python -m scripts.street_plates [--reload] — compare against shop.glb."""
import sys
from types import SimpleNamespace

from PIL import Image, ImageDraw
import trimesh

from core.architecture import BuildRequest, build, export_mesh_artifact
from core.architecture.machiya import PRODUCT, street_defects
from .castle_plates import geometry, view
from .pagoda_plates import OUT


def inspect(path):
    scene = trimesh.load_scene(path, process=False)
    members = []
    pierced = 0
    for node in scene.graph.nodes_geometry:
        matrix, key = scene.graph[node]
        raw = scene.geometry[key]
        vertices = trimesh.transform_points(raw.vertices, matrix)
        lo, hi = vertices.min(0), vertices.max(0)
        role = node.split('.')[-2]
        cube = False
        if role in ('bank', 'stepping', 'earth', 'bridge', 'post'):
            mesh = trimesh.Trimesh(vertices, raw.faces)
            assert mesh.is_volume, node
            cube = mesh.euler_number == 2 and abs(mesh.volume - (hi-lo).prod()) < 1e-6
            pierced += int(role == 'post' and mesh.euler_number == 0)
        members.append(SimpleNamespace(id=node, role=role, position=(lo+hi)/2,
                                        dimensions=hi-lo, block_type='CUBE' if cube else 'MESH'))
    issues = list(street_defects(members, 5.8, 17, tol=2e-6))
    assert not issues, issues[:5]
    assert pierced == 24, pierced
    print(pierced, 'pierced posts; 5 clear, supported routes')


def compare():
    plate = Image.new('RGB', (1200, 1660), '#272633')
    for i, name in enumerate(('shop', 'street')):
        path = OUT / f'{name}.glb'
        tri, rgb, boxes = geometry(path)
        print(name, len(boxes), 'members;', len(tri), 'faces')
        frame, color, _ = geometry(path, ('tile','gable','lath','plaster','lattice'))
        size = (1200, 760)
        views = [
            ('exterior', view(tri,rgb,[.48,.63,-1],[0,2,-1],(22,29)[i],size)),
            ('interior', view(frame,color,[.32,1,-1],[0,2,-1],(26,33)[i],size)),
            ('section', view(frame,color,[0,0,-1],[0,2.6,-5.93],(10,20)[i],size,(2,-5.935))),
            ('threshold', view(tri,rgb,[.55,.74,-1],[2.1,.62,-8.6],4,size)),
        ]
        for row, (label, image) in enumerate(views):
            image.save(OUT / f'street-{name}-{label}.png')
            x, y = i*600, row*415
            plate.paste(image.resize((600,380), Image.Resampling.LANCZOS), (x,y))
            ImageDraw.Draw(plate).text((x+12,y+388), f'{name} / {label}', font_size=18)
    plate.save(OUT / 'street.png')


if __name__ == '__main__':
    path = OUT / 'street.glb'
    if '--reload' not in sys.argv:
        OUT.mkdir(parents=True, exist_ok=True)
        result = build(BuildRequest(product=PRODUCT, seed=17, parameters={'row': True}))
        assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
        export_mesh_artifact(result.scene, path)
    inspect(path)
    compare()
