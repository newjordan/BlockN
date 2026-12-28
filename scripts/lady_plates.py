"""OPENBLAS_NUM_THREADS=1 python -m scripts.lady_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.lady_chapel import faults
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'lady.glb'
    expected = None
    if '--reload' not in sys.argv:
        result = build(BuildRequest(product='gothic-cathedral', detail='concept', parameters={'lady_chapel':True}))
        assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status != 'pass']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    errors = list(faults(boxes,b=5.4))
    assert not errors, errors[:8]+errors[-4:]
    print(path, len(boxes), 'members', len(tri), 'faces; both ambulatories, stairs and reliquary crossing clear')
    sheet = Image.new('RGB', (1800, 1260), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [.78, .49, 1], [0, 20, 14], 126, None),
        ('interior', [.15, .05, -1], [0, 6, 50], 21, (2,47)),
        ('section', [-1, .08, 0], [0, 4, 44], 34, (0,0)),
        ('crypt', [-1, .12, .18], [0, -2, 47.4], 9, (0,-6)),
    ]):
        center[1] += 4.95
        im = view(tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'lady-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'GOTHIC CATHEDRAL   /   STAR OF THE SEA    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'lady.png')


if __name__ == '__main__':
    main()
