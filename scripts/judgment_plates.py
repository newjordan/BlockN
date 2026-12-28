"""OPENBLAS_NUM_THREADS=1 python -m scripts.judgment_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.judgment import clear
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'judgment.glb'
    expected = None
    if '--reload' not in sys.argv:
        result = build(BuildRequest(product='gothic-cathedral', detail='concept', parameters={'judgment':True,'chapels':True}))
        assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status == 'fail']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    import numpy as np
    for x in np.linspace(14.5,16.32,12):
        lo,hi = boxes.transpose(1,0,2)
        hit = (lo[:,0]<x+.09)&(hi[:,0]>x-.09)&(lo[:,2]<6.05)&(hi[:,2]>5.35)
        assert np.any(hit & (abs(hi[:,1]-.45)<.001))
        assert not np.any(hit & (hi[:,1]>.451) & (lo[:,1]<2.55))
    assert clear(boxes)  # stair landing and treasury
    print(path, len(boxes), 'members', len(tri), 'faces; treasury stair and procession clear')
    sheet = Image.new('RGB', (1800, 1260), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [1, .38, -.59], [4, 20, 1], 92, None),
        ('interior', [-.32, .18, -1], [22, 10, 6], 15, (2, 5.7)),
        ('section', [0, 0, -1], [20, 8, 6], 27, (2, 5.7)),
        ('relief', [1, .08, -.19], [28, 4.7, 5.7], 10, None),
    ]):
        im = view(tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'judgment-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'GOTHIC CATHEDRAL   /   JUDGMENT    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'judgment.png')


if __name__ == '__main__':
    main()
