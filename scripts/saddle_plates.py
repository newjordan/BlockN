"""OPENBLAS_NUM_THREADS=1 python -m scripts.saddle_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.citadel_bridge import Bridge, PRODUCT, clear
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'saddle.glb'
    expected = None
    request = BuildRequest(product=PRODUCT, variant="siphon", detail='concept')
    if '--reload' not in sys.argv:
        result = build(request)
        assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status == 'fail']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    assert clear(Bridge(request), boxes)
    print(path, len(boxes), 'members', len(tri), 'faces; road, leats, stairs, causeway and pressure bores clear')
    sheet = Image.new('RGB', (1800, 1890), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [-1,.48,.51], [0,17,48], 217, None),
        ('interior', [-.22,.32,-1], [0,24,79], 28, (2,72)),
        ('section', [-1,0,0], [0,18,109], 109, (0,4)),
        ('valves', [.24,.34,-1], [0,26,78], 17, (2,75)),
        ('causeway', [-1,.44,-.52], [0,16,110], 106, None),
        ('stairs', [-.12,.55,-1], [0,18,73], 24, (2,66)),
    ]):
        im = view(tri, rgb, eye, center, span, (1800, 1200), cut)
        if name == 'section':
            # Poché the square-cut masonry through the pressure line. Leave
            # curved voussoirs to the mesh renderer, not bounding rectangles.
            draw = ImageDraw.Draw(im)
            scale = im.width/span
            for (x,y,z),(X,Y,Z) in boxes:
                if x < cut[1] < X and y >= 7.499 and Y <= 25.501:
                    draw.rectangle((900+(z-center[2])*scale,600-(Y-center[1])*scale,
                                    900+(Z-center[2])*scale,600-(y-center[1])*scale),
                                   fill='#ce9865')
        im.save(OUT / f'saddle-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'THE SADDLE   /   INVERTED SIPHON    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'saddle.png')


if __name__ == '__main__':
    main()
