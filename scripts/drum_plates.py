"""python -m scripts.drum_plates [--reload]"""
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
    for col, name in enumerate(('blind', 'patrol')):
        path = OUT / f'drum-{name}.glb'
        if '--reload' not in sys.argv:
            c = Castle(BuildRequest(product='norman-castle', detail='concept', seed=13))
            c.drum_tower(10, 0, 2.9, 11.6, 'concept', patrol=8 if col else None)
            for a, b in ((-8, -2.9), (2.9, 8)):
                c.curtain('z', a, b, 10, 1, 8, 2.2, 'concept')
            export_mesh_artifact(compile_document(c.document({})).scene, path)
        parts = reload_parts(path)
        boxes = [(k.split('.')[1], Bounds(*m.bounds)) for k, m in parts.items()]
        passed = castleworks.drum_route((10, 0, 2.9, 8), [(r, b) for r, b in boxes
                                        if r.startswith('drum_')], [b for _, b in boxes])
        assert passed == bool(col), boxes[0]
        tri, rgb, _ = geometry(path)
        print(name, len(parts), len(tri), 'patrol', passed)
        for row, (label, eye, center, span, cut) in enumerate([
            ('exterior', [-1, .48, -.67], [10, 8, 0], 28, None),
            ('interior', [-1, .56, -.51], [9, 9, 0], 12, (0, 8.48)),
            ('longitudinal section', [-1, 0, 0], [9, 7, 0], 16, (0, 8.88)),
        ]):
            im = view(tri, rgb, eye, center, span, (900, 615), cut)
            sheet.paste(im.resize((600, 410), Image.Resampling.LANCZOS), (600*col, 440*row))
            ImageDraw.Draw(sheet).text((600*col+12, 440*row+413), f'{name} / {label}', font_size=18)
    sheet.save(OUT / 'drum.png')


if __name__ == '__main__':
    main()
