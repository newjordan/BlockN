"""python -m scripts.barbican_plates [--reload]"""
import sys
import numpy as np

from core.architecture import BuildRequest
from core.architecture.castle import Castle
from core.architecture.compiler import compile_document
from core.architecture.grammar import Bounds, paved_below
from scripts.castle_plates import OUT, Image, ImageDraw, export_mesh_artifact, geometry, view
from scripts.drawbridge_plates import inspect as check_bridge, reload_parts


def export(path):
    c = Castle(BuildRequest(product='norman-castle', detail='concept', seed=13))
    c.gate_tower(0, 0, 6.4, 6.5, 0, 11, 1.25, barbican=True)
    export_mesh_artifact(compile_document(c.document({})).scene, path)


def inspect(parts):
    check_bridge(parts)
    boxes = {k: Bounds(*m.bounds) for k, m in parts.items()}

    def walk(low, high):
        lane = Bounds(low, high)
        assert paved_below(lane, boxes.values()), 'lost pavement'
        assert not any(lane.intersects(b) for b in boxes.values()), 'blocked passage'

    walk((-5, 0, -12.85), (.85, 2.1, -11.15))
    walk((-.85, 0, -12.85), (.85, 2.1, -6.5))
    walk((.8, 0, -9), (3.35, 2.1, -8.1))
    steps = sorted((b for k, b in boxes.items() if '.stair.' in k), key=lambda b: b.low[1])
    assert len(set(b.low[1] for b in steps)) == 23, 'flight'
    for step in steps:
        assert paved_below(step, boxes.values()), 'unsupported step'

    for i in range(23):
        end = -9-.3*i
        walk((2.35, 4.2*(i+1)/23, end-.3), (3.35, 4.2*(i+1)/23+2.1, end))
    for low, high in [((-4.5, 4.2, -17), (4.5, 6.3, -15.95)),
                      ((-4.5, 4.2, -17), (-3.45, 6.3, -7)),
                      ((3.45, 4.2, -17), (4.5, 6.3, -7)),
                      ((-4.5, 4.2, -8.05), (4.5, 6.3, -7))]:
        walk(low, high)
    # Each radial joint has a shared four-vertex face, even across the key.
    for axis, cross in [(0, -4.2), (2, -7.3)]:
        stones = [m for k, m in parts.items() if '.gate_arch.' in k and
                  abs(m.centroid[axis]-cross) < .01 and m.centroid[2] < -6.5]
        assert len(stones) == 11, 'arch count'
        stones.sort(key=lambda m: m.centroid[2-axis])
        vertices = [set(map(tuple, np.round(m.vertices, 4))) for m in stones]
        assert all(len(a & b) == 4 for a, b in zip(vertices, vertices[1:])), 'open joint'


def main():
    path = OUT / 'barbican.glb'
    if '--reload' not in sys.argv:
        export(path)
    inspect(reload_parts(path))
    sheet = Image.new('RGB', (1800, 1840), '#24282c')
    for col, name in enumerate(('drawbridge', 'barbican')):
        tri, rgb, boxes = geometry(OUT / f'{name}.glb')
        print(name, len(boxes), 'members', len(tri), 'faces')
        for row, (label, eye, center, span, cut) in enumerate([
            ('exterior', [-1, .62, -.65], [0, 5.5, -5], 53, None),
            ('interior', [-1, .65, -.42], [0, 2, -11], 26, (0, -3.4)),
            ('section', [-1, 0, 0], [0, 5.5, -5], 35, (0, 0)),
            ('side gate', [-1, .3, .52], [-4, 2.5, -12], 18, None),
        ]):
            if not col and row == 3:
                label, center = "bare counterbank", [0, 0, -5]
            im = view(tri, rgb, eye, center, span, (1350, 645), cut)
            sheet.paste(im.resize((900, 430), Image.Resampling.LANCZOS), (900*col, 460*row))
            ImageDraw.Draw(sheet).text((900*col+12, 460*row+433), f'{name} / {label}', font_size=18)
    sheet.save(OUT / 'barbican.png')


if __name__ == '__main__':
    main()
