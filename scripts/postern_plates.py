"""Run python -m scripts.postern_plates [--reload]."""
import sys

from core.architecture.grammar import Bounds, paved_below
from scripts.castle_plates import OUT, Image, ImageDraw, geometry, plates, trimesh, view


def inspect(boxes):
    def role(name):
        return [b for key, b in boxes.items() if f'.{name}.' in key]

    def crossing(y, start, end, half=.5):
        return Bounds((x-half, y, start), (x+half, y+2.1, end))

    beams = sorted(role('bridge'), key=lambda b: b.low[1])
    assert len(beams) == 20, 'missing timber'
    x = -1.9946732
    beds = role('curtain_wall') + role('gallery_pier')
    for z in (21.1, 24.0):
        assert paved_below(crossing(7.84, z, z+.25, .89), beds), 'lost bearing'
    for layer, end in zip([beams[i:i+5] for i in range(0, 20, 5)], [24.314, 23.934, 23.554, 23.174]):
        y = layer[0].high[1]
        assert paved_below(crossing(y, 19.913, end, .89), layer), 'broken deck'
        assert all(.14 <= b.span(1) <= .19 for b in layer)
    for foot in [crossing(7.84, 24.314, 25.5), crossing(y, 16.8, 23.174)] + [
            crossing(b.high[1], b.high[2]-.38, b.high[2]) for b in beams[:15:5]]:
        assert paved_below(foot, boxes.values()), 'broken threshold ' + str(foot)
        assert not any(foot.intersects(b) for b in boxes.values()), 'blocked crossing'


def main():
    plates('postern', '--reload' in sys.argv)
    scene = trimesh.load_scene(OUT / 'postern.glb', process=False)
    boxes = {}
    for node in scene.graph.nodes_geometry:
        matrix, key = scene.graph[node]
        v = trimesh.transform_points(scene.geometry[key].vertices, matrix)
        boxes[node] = Bounds(tuple(v.min(0)), tuple(v.max(0)))
    inspect(boxes)
    print('Five clear, paved prisms from curtain to hall')
    sheet = Image.new('RGB', (1600, 1640), '#23272a')
    for col, name in enumerate(('gallery', 'postern')):
        tri, rgb, _ = geometry(OUT / f'{name}.glb')
        for row, (label, eye, center, span, cut) in enumerate([
            ('rear exterior', [.5, .52, 1], [0, 12, 10], 78, None),
            ('interior', [.2, .24, -1], [-2, 9, 18], 13, (2, 16)),
            ('section', [-1, 0, 0], [-2, 7, 21], 19, (0, -2)),
            ('postern', [.45, .64, 1], [-2, 9, 22], 11, None),
        ]):
            im = view(tri, rgb, eye, center, span, (1200, 570), cut)
            sheet.paste(im.resize((800, 380), Image.Resampling.LANCZOS), (800*col, 410*row))
            ImageDraw.Draw(sheet).text((800*col+12, 410*row+383), f'{name} / {label}', font_size=18)
    sheet.save(OUT / 'postern-comparison.png')


if __name__ == '__main__':
    main()
