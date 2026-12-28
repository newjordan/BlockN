"""OPENBLAS_NUM_THREADS=1 python -m scripts.song_school_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.song_school import faults
from core.architecture.high_walk import clear
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'song_school.glb'
    expected = None
    if '--reload' not in sys.argv:
        result = build(BuildRequest(product='gothic-cathedral', detail='concept', parameters={'song_school':True,'chapels':True}))
        assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status != 'pass']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    errors = list(faults(boxes,5.7024))
    assert not errors, errors[:8]
    assert clear(boxes)
    print(path, len(boxes), 'members', len(tri), 'faces; school aisle, 56 rises, crossing and triforium clear')
    sheet = Image.new('RGB', (1800, 1260), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [-1, .45, -.82], [-7, 20, 1], 105, None),
        ('interior', [-1, .12, .08], [-31, 9, 5.7], 32, (0, -41.8)),
        ('section', [0, 0, -1], [-21, 11, 6], 54, (2, 5.7)),
        ('stalls', [-1, .39, -.33], [-35, 2, 5.7], 12, (0,-39.9)),
    ]):
        im = view(tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'song_school-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'GOTHIC CATHEDRAL   /   SCHOLA CANTORUM    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'song_school.png')


if __name__ == '__main__':
    main()
