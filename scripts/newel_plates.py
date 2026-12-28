"""Run python -m scripts.newel_plates [--reload]."""
import sys

from core.architecture.service import author_document
from scripts.castle_plates import (OUT, Image, ImageDraw, BuildRequest, build, export_mesh_artifact,
                                   geometry, np, trimesh, view)

REQUEST = dict(product='norman-keep', variant='square', profile='giant', detail='concept', seed=1)


def inspect(boxes, placements):
    """Check each elevated newel's full footprint against contiguous beam tops."""
    beams = [boxes[p.id] for p in placements if p.role == 'newel_bearer' and p.id in boxes]
    assert beams, 'no bearers'
    checked = 0
    for y in sorted({round(b[1, 1], 4) for b in beams}):
        row = sorted((b for b in beams if abs(b[1, 1]-y) < .0001), key=lambda b: b[0, 2])
        stones = [boxes[p.id] for p in placements if p.parameters.get('construction') == 'stone newel'
                  and abs(boxes[p.id][0, 1]-y) < .0001]
        assert len(stones) == 8, 'unseated shaft'
        low, high = np.min(stones, axis=(0, 1)), np.max(stones, axis=(0, 1))
        assert row[0][0, 2] <= low[2] and row[-1][1, 2] >= high[2], 'short seat'
        for i, b in enumerate(row):
            assert b[0, 0] < low[0] and b[1, 0] > high[0], 'short beam'
            if i:
                assert abs(row[i-1][1, 2]-b[0, 2]) < .0001, 'broken row'
        checked += 1
    assert checked == 3
    return len(beams)


def main():
    path = OUT / 'newel.glb'
    if '--reload' not in sys.argv:
        result = build(BuildRequest(**REQUEST))
        print([(c.code, c.status) for c in result.quality.checks if c.status != 'pass'])
        assert not result.quality.counts['fail']
        export_mesh_artifact(result.scene, path)
    scene = trimesh.load_scene(path, process=False)
    boxes = {}
    for node in scene.graph.nodes_geometry:
        matrix, key = scene.graph[node]
        v = trimesh.transform_points(scene.geometry[key].vertices, matrix)
        boxes[node] = np.array([v.min(0), v.max(0)])
    print(inspect(boxes, author_document(REQUEST).placements), 'transfer beams')
    sheet = Image.new('RGB', (1500, 1500), '#23272a')
    for col, name in enumerate(('newel-before', 'newel')):
        tri, rgb, bounds = geometry(OUT / f'{name}.glb')
        print(name, len(bounds), len(tri))
        for row, (label, eye, center, span, cut) in enumerate([
            ('exterior', [-.65, .5, -1], [0, 17, 0], 75, None),
            ('interior', [-.32, .23, -1], [0, 11, 3], 27, (2, 2.96)),
            ('section', [0, 0, -1], [0, 15, 3], 52, (2, 3)),
        ]):
            im = view(tri, rgb, eye, center, span, (1200, 750), cut)
            im.save(OUT / f'{name}-{label}.png')
            sheet.paste(im.resize((750, 468), Image.Resampling.LANCZOS), (750*col, 500*row))
            ImageDraw.Draw(sheet).text((750*col+15, 500*row+473), f'{name} / {label}', font_size=18)
    sheet.save(OUT / 'newel.png')


if __name__ == '__main__':
    main()
