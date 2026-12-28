"""python -m scripts.torii_plates [--reload]; preserve torii-before.glb."""
import sys

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.torii import PRODUCT
from core.architecture.io import export_mesh_artifact
from .castle_plates import geometry, view
from .pagoda_plates import OUT


def inspect_gate(scene):
    parts = {}
    for node in scene.graph.nodes_geometry:
        transform, key = scene.graph[node]
        m = scene.geometry[key].copy().apply_transform(transform)
        m.merge_vertices(merge_norm=True, merge_tex=True)
        assert m.is_volume
        assert m.bounds[0,1] >= 2 or m.bounds[1,0] < -.5 or m.bounds[0,0] > .5
        parts.setdefault(node.split('.')[1], []).append(m)
    tie, = parts['tie']
    cap, = parts['shimaki']
    assert len(parts['post']) == 2
    for post in parts['post']:
        assert post.euler_number == 0, 'missing mortise'
        def same_side(role):
            match, = [m for m in parts[role] if m.centroid[0]*post.centroid[0] > 0]
            return match
        wedge, seat = same_side('wedge'), same_side('seat')
        assert np.isclose(post.bounds[0,1], same_side('plinth').bounds[1,1])
        assert np.isclose(post.bounds[1,1], seat.bounds[0,1])
        assert np.isclose(tie.bounds[1,1], wedge.bounds[0,1])
        for y in (tie.bounds[0,1], wedge.bounds[1,1]):
            rim = post.vertices[np.isclose(post.vertices[:,1],y)]
            assert np.count_nonzero(np.isclose(abs(rim[:,2]),tie.extents[2]/2)) == 4
            assert wedge.bounds[0,0] < rim[:,0].min() < rim[:,0].max() < wedge.bounds[1,0]
        for x,y,z in seat.vertices:
            if y > seat.bounds[0,1]+.01:
                assert np.isclose(y, cap.vertices[np.isclose(cap.vertices[:,0],x),1].min())
    return len(parts['post'])

def compare():
    plate = Image.new('RGB', (1200, 1700), '#282832')
    for col, name in enumerate(('torii-before', 'torii')):
        path = OUT / f'{name}.glb'
        tri, rgb, boxes = geometry(path)
        print(name, len(boxes), 'members;', len(tri), 'faces')
        if col:
            print('pierced posts:', inspect_gate(trimesh.load_scene(path, process=False)))
        frame, color, _ = geometry(path, ('tie','wedge','tablet'))
        views = [
            ('exterior', view(tri, rgb, [.55,.21,-1], [0,2.25,0], 8.6, (1200,780))),
            ('interior', view(frame, color, [-1,.08,-.24], [1.78,3.74,0], 2.05, (1200,780))),
            ('section', view(tri, rgb, [0,.17,-1], [1.75,3.76,0], 2.25, (1200,780), (2,0))),
            ('joint', view(tri, rgb, [-.84,-.38,-1], [1.75,3.76,0], 2.45, (1200,780))),
        ]
        for row, (label, image) in enumerate(views):
            image.save(OUT / f'{name}-{label}.png')
            x, y = col*600, row*425
            plate.paste(image.resize((600,390), Image.Resampling.LANCZOS), (x,y))
            ImageDraw.Draw(plate).text((x+12,y+398), f'{name} / {label}', font_size=18)
    plate.save(OUT / 'torii.png')


if __name__ == '__main__':
    if '--reload' not in sys.argv:
        result = build(BuildRequest(product=PRODUCT, seed=17))
        assert result.quality.status == 'pass'
        export_mesh_artifact(result.scene, OUT / 'torii.glb')
    compare()
