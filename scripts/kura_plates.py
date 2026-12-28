"""python -m scripts.kura_plates [--reload]; preserve kura-before.glb."""
import sys

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.kura import PRODUCT, FLOOR
from core.architecture.io import export_mesh_artifact
from .castle_plates import geometry, view
from .pagoda_plates import OUT


def bearings(path):
    """Measure contacts on world-space timber vertices, not design coordinates."""
    scene = trimesh.load_scene(path, process=False)
    parts = {}
    for node in scene.graph.nodes_geometry:
        matrix, key = scene.graph[node]
        for role in ('post','tie','strut','purlin','rafter','jamb','lintel'):
            if f'.{role}.' in node:
                v = trimesh.transform_points(scene.geometry[key].vertices, matrix)
                parts.setdefault(role, []).append(v)

    def contact(lower, upper):
        return (abs(lower[:,1].max()-upper[:,1].min()) < 1e-5 and
                all(min(lower[:,i].max(),upper[:,i].max()) -
                    max(lower[:,i].min(),upper[:,i].min()) > .14 for i in (0,2)))

    for role in ('post','jamb'):
        assert all(np.isclose(v[:,1].min(), FLOOR) for v in parts[role])
    for top, base, n in [('lintel','jamb',2), ('tie','post',2), ('strut','tie',1)]:
        for v in parts[top]:
            assert sum(contact(w,v) for w in parts[base]) == n
    assert len(parts['purlin']) == 3
    for beam in parts['purlin']:
        support = 'strut' if abs(beam[:,0].mean()) < .2 else 'tie'
        assert sum(contact(v,beam) for v in parts[support]) == len(parts['tie'])
    # Each sloped soffit must match two complete seat profiles in section.
    for v in parts['rafter']:
        ends = [v[v[:,0]==x,1].min() for x in (v[:,0].min(),v[:,0].max())]
        hits = 0
        for beam in parts['purlin']:
            xs = np.unique(beam[:,0])
            xs = xs[(xs >= v[:,0].min()) & (xs <= v[:,0].max())]
            if len(xs) != 2:
                continue
            assert beam[:,2].min() <= v[:,2].min() < v[:,2].max() <= beam[:,2].max()
            heights = [beam[beam[:,0]==x,1].max() for x in xs]
            assert np.allclose(heights, np.interp(xs, [v[:,0].min(),v[:,0].max()], ends), atol=1e-6)
            hits += 1
        assert hits == 2
    return len(parts['tie']), 2*len(parts['rafter'])


def compare():
    plate = Image.new('RGB', (1200, 1700), '#282832')
    for col, name in enumerate(('kura-before', 'kura')):
        path = OUT / f'{name}.glb'
        tri, rgb, boxes = geometry(path)
        print(name, len(boxes), 'members;', len(tri), 'faces')
        if col:
            print('bents, rafter seats:', bearings(path))
        frame, color, _ = geometry(path, ('tile','plaster','joint_bed','diamond','core'))
        views = [
            ('exterior', view(tri, rgb, [.7,.33,-1], [0,2.6,0], 14, (1200,780))),
            ('interior', view(frame, color, [.45,.58,-1], [0,2.6,0], 14, (1200,780), (2,-4))),
            ('section', view(tri, rgb, [0,.04,-1], [0,2.6,0], 9, (1200,780), (2,-2.52))),
            ('joint', view(frame, color, [1,.51,-.72], [1.84,3.7,-2.52], 2.8, (1200,780))),
        ]
        for row, (label, image) in enumerate(views):
            image.save(OUT / f'{name}-{label}.png')
            x, y = col*600, row*425
            plate.paste(image.resize((600,390), Image.Resampling.LANCZOS), (x,y))
            ImageDraw.Draw(plate).text((x+12,y+398), f'{name} / {label}', font_size=18)
    plate.save(OUT / 'kura.png')


if __name__ == '__main__':
    if '--reload' not in sys.argv:
        result = build(BuildRequest(product=PRODUCT, seed=17))
        assert result.quality.status == 'pass'
        export_mesh_artifact(result.scene, OUT / 'kura.glb')
    compare()
