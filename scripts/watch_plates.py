"""python -m scripts.watch_plates [--reload]"""
import sys
from core.architecture import BuildRequest, castleworks
from core.architecture.castle import Castle
from core.architecture.compiler import compile_document
from core.architecture.grammar import Bounds
from scripts.castle_plates import OUT, Image, ImageDraw, geometry, view, export_mesh_artifact
from scripts.drawbridge_plates import reload_parts


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sheet = Image.new('RGB', (1200, 1320), '#23272a')
    for col, name in enumerate(('blind', 'guardroom')):
        path = OUT / f'watch-{name}.glb'
        if '--reload' not in sys.argv:
            c = Castle(BuildRequest(product='norman-castle', detail='concept', seed=13))
            c.square_tower(10, 10, 5, 11.2, 'concept', turn=8 if col else None)
            for axis in ('x', 'z'):
                c.curtain(axis, 1, 7.5, 10, 1, 8, 2.2, 'concept')
            export_mesh_artifact(compile_document(c.document({})).scene, path)
        parts = reload_parts(path)
        boxes = [(k.split('.')[1], Bounds(*m.bounds)) for k, m in parts.items()]
        passed = castleworks.watch_route((10, 10, 2.5, 8, 11.2), [(r, b) for r, b in boxes
                                        if r != 'mural_tower'], [b for _, b in boxes])
        assert passed == bool(col), boxes[0]
        tri, rgb, _ = geometry(path)
        print(name, len(parts), len(tri), 'patrol', passed)
        for row, (label, eye, center, span, cut) in enumerate([
            ('exterior', [-1, .48, -.67], [8, 6.5, 8], 27, None),
            ('interior', [-1, .56, -.51], [10, 9, 10], 10, (0, 8.25)),
            ('longitudinal section', [-1, 0, 0], [9, 7, 8], 16, (0, 8.88)),
        ]):
            im = view(tri, rgb, eye, center, span, (900, 615), cut)
            sheet.paste(im.resize((600, 410), Image.Resampling.LANCZOS), (600*col, 440*row))
            ImageDraw.Draw(sheet).text((600*col+12, 440*row+413), f'{name} / {label}', font_size=18)
    sheet.save(OUT / 'watch.png')


if __name__ == '__main__':
    main()
