"""python -m scripts.machiya_plates [--reload]; preserve shop-before.glb."""
import sys

from PIL import Image, ImageDraw
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.io import export_mesh_artifact
from .castle_plates import geometry, view
from .pagoda_plates import OUT


def compare():
    plate = Image.new('RGB', (1200, 1700), '#282832')
    for col, name in enumerate(('shop-before', 'shop')):
        path = OUT / f'{name}.glb'
        tri, rgb, boxes = geometry(path)
        scene = trimesh.load_scene(path, process=False)
        pierced = 0
        for node in scene.graph.nodes_geometry:
            if '.post.' in node:
                raw = scene.geometry[scene.graph[node][1]]
                mesh = trimesh.Trimesh(raw.vertices, raw.faces)
                assert mesh.is_volume
                pierced += int(mesh.euler_number == 0)
        print(name, len(boxes), 'members;', len(tri), 'faces;', pierced, 'pierced posts')
        frame, color, _ = geometry(path, ('tile', 'gable', 'plaster', 'lath', 'lattice'))
        views = [
            ('exterior', view(tri, rgb, [.65,.58,-1], [0,2.4,0], 18, (1200,780))),
            ('interior', view(frame, color, [.5,.29,-1], [0,2.6,-4.8], 11, (1200,780), (2,-7))),
            ('section', view(frame, color, [0,0,-1], [0,2.6,-5.93], 8.5, (1200,780), (2,-5.935))),
            ('joint', view(frame, color, [-1,.42,-.63], [-2.55,3.67,-5.93], 1.45, (1200,780))),
        ]
        for row, (label, image) in enumerate(views):
            image.save(OUT / f'{name}-{label}.png')
            x, y = col*600, row*425
            plate.paste(image.resize((600,390), Image.Resampling.LANCZOS), (x,y))
            ImageDraw.Draw(plate).text((x+12,y+398), f'{name} / {label}', font_size=18)
    plate.save(OUT / 'shop.png')


if __name__ == '__main__':
    if '--reload' not in sys.argv:
        result = build(BuildRequest(product='kyoto-courtyard-machiya', seed=17))
        assert result.quality.status == 'pass'
        export_mesh_artifact(result.scene, OUT / 'shop.glb')
    compare()
