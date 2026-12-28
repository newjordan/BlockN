"""OPENBLAS_NUM_THREADS=1 python -m scripts.belvedere_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.germancastles import BAVARIA
from core.architecture.belvedere import clear
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'belvedere.glb'
    expected = None
    if '--reload' not in sys.argv:
        result = build(BuildRequest(product=BAVARIA, seed=41, parameters={'roofline':'dormered-ridge'}))
        assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status == 'fail']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    assert clear(tri)
    print(path, len(boxes), 'members', len(tri), 'faces; two loggias, 140 rises and summit walk clear')
    sheet = Image.new('RGB', (1800, 1260), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [.31, .32, -1], [0, 39, 0], 175, None),
        ("interior", [-.44,.27,-1], [-28.5,39,-16.6], 12, (2,-16.9)),
        ("section", [0,0,-1], [-28.5,49,-16.6], 54, (2,-16.6)),
        ("lantern", [.32,-.12,-1], [-28.5,61,-16.6], 15, (2,-18)),
    ]):
        im = view(tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'belvedere-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'PALAS   /   LAKE STAIR    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'belvedere.png')


if __name__ == '__main__':
    main()
