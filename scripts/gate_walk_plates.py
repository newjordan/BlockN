"""python -m scripts.gate_walk_plates [--reload]"""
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
    for col, name in enumerate(('isolated', 'crossing')):
        path = OUT / f'gate-walk-{name}.glb'
        if '--reload' not in sys.argv:
            c = Castle(BuildRequest(product='norman-castle', detail='concept', seed=13))
            c.gate_tower(0, 0, 6.4, 6.5, 0, 12.6, 1.25, patrol=8 if col else None)
            for lo, hi in ((-9, -3.2), (3.2, 9)):
                c.curtain('x', lo, hi, 1.8, -1, 8, 2.2, 'concept')
            export_mesh_artifact(compile_document(c.document({})).scene, path)
        parts = reload_parts(path)
        boxes = [(k.split('.')[1], Bounds(*m.bounds)) for k, m in parts.items()]
        passed = castleworks.gate_route((0, 0, 6.4, 6.5, 8), boxes)
        assert passed == bool(col), boxes[0]
        tri, rgb, _ = geometry(path)
        print(name, len(parts), len(tri), 'patrol', passed)
        for row, (label, eye, center, span, cut) in enumerate([
            ('exterior', [-1, .48, -.67], [0, 6.5, 3], 26, None),
            ('interior', [-.55, .48, -1], [0, 8, 3], 12, (2, 1.95)),
            ('longitudinal section', [0, 0, -1], [0, 7, 3], 18, (2, 2.925)),
        ]):
            im = view(tri, rgb, eye, center, span, (900, 615), cut)
            sheet.paste(im.resize((600, 410), Image.Resampling.LANCZOS), (600*col, 440*row))
            ImageDraw.Draw(sheet).text((600*col+12, 440*row+413), f'{name} / {label}', font_size=18)
    sheet.save(OUT / 'gate-walk.png')


if __name__ == '__main__':
    main()
