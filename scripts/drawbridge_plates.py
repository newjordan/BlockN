"""python -m scripts.drawbridge_plates [--reload]"""
import sys
import numpy as np

from core.architecture import BuildRequest
from core.architecture.castle import Castle
from core.architecture.compiler import compile_document
from core.architecture.grammar import Bounds, paved_below
from scripts.castle_plates import OUT, Image, ImageDraw, export_mesh_artifact, geometry, trimesh, view


def export(path, leaf=True):
    c = Castle(BuildRequest(product='norman-castle', detail='concept', seed=13))
    c.gate_tower(0, 0, 6.4, 6.5, 0, 11, 1.25, drawbridge=leaf)
    export_mesh_artifact(compile_document(c.document({})).scene, path)


def reload_parts(path):
    scene = trimesh.load_scene(path, process=False)
    return {node: scene.geometry[key].copy().apply_transform(matrix)
            for node in scene.graph.nodes_geometry for matrix, key in [scene.graph[node]]}


def inspect(parts):
    boxes = {k: Bounds(*m.bounds) for k, m in parts.items()}
    beds = [b for k, b in boxes.items() if '.bridge_bed.' in k]
    lane = Bounds((-.85, 0, -6.5), (.85, 2.1, 6.5))
    assert paved_below(lane, boxes.values()), 'deck gap'
    assert not any(lane.intersects(b) for b in boxes.values()), 'blocked gate'
    for s in (-1, 1):
        def side(role):
            found = [m for k, m in parts.items() if f'.{role}.' in k and m.centroid[0]*s > 0]
            assert len(found) == 1, role
            found[0].merge_vertices(merge_norm=True, merge_tex=True)
            assert found[0].is_volume, role
            return found[0]

        pin, seat = side('bridge_pin'), side('bridge_socket')
        # Both cast ends share every sampled vertex of the lower semicircle.
        def arc(mesh):
            return {(round(float(y), 5), round(float(z), 5)) for _, y, z in mesh.vertices
                    if y <= -.259 and abs(z+.8) < .11}
        assert len(arc(pin)) == 13 and arc(pin) == arc(seat), 'journal mismatch'
        assert paved_below(Bounds(*seat.bounds), beds), 'socket footing'
        girder = next((b for k, b in boxes.items() if '.bridge_leaf.' in k and
                       b.low[1] < 0 and b.low[0]*s > 0), None)
        assert girder and np.allclose(sorted(s*pin.bounds[:, 0]), [1., 1.48]) and np.allclose(
            sorted(s*seat.bounds[:, 0]), [1.1, 1.42]), 'pin reach'
        assert np.allclose([girder.low[1:], girder.high[1:]], [[-.4, -5], [-.12, -.6]])
        assert np.allclose(sorted(s*np.array([girder.low[0], girder.high[0]])), [.72, 1.])
        assert paved_below(Bounds((girder.low[0], -.4, -5), (girder.high[0], 0, -4.65)), beds), 'toe'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sheet = Image.new('RGB', (1600, 1640), '#23272a')
    for col, name in enumerate(('drawbridge-before', 'drawbridge')):
        path = OUT / f'{name}.glb'
        if '--reload' not in sys.argv:
            export(path, bool(col))
        tri, rgb, boxes = geometry(path)
        if col:
            inspect(reload_parts(path))
            print(len(boxes), 'members', len(tri), 'faces; two sockets, 13 m paved gate route')
        for row, (label, eye, center, span, cut) in enumerate([
            ('exterior', [-.65, .52, -1], [0, 5, 1], 38, None),
            ('interior', [-.55, .32, -1], [0, 2, 2], 14, (0, 0)),
            ('section', [-1, 0, 0], [0, 1.2, 0], 15, (0, .85)),
            ('heel bearing', [1, -.2, -.45], [1.2, -.15, -.8], 2.8, None),
        ]):
            im = view(tri, rgb, eye, center, span, (1200, 570), cut)
            sheet.paste(im.resize((800, 380), Image.Resampling.LANCZOS), (800*col, 410*row))
            ImageDraw.Draw(sheet).text((800*col+12, 410*row+383), f'{name} / {label}', font_size=18)
    sheet.save(OUT / 'drawbridge.png')


if __name__ == '__main__':
    main()
