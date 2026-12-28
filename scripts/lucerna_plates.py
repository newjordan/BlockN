"""OPENBLAS_NUM_THREADS=1 python -m scripts.lucerna_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.lucerna import faults
from core.architecture.cathedral import Cathedral
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'lucerna.glb'
    request = BuildRequest(product='gothic-cathedral', detail='concept', parameters={'great_lantern':True})
    expected = None
    if '--reload' not in sys.argv:
        result = build(request)
        assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status != 'pass']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    errors = list(faults(boxes, Cathedral(request).cross))
    assert not errors, errors[:8]+errors[-4:]
    print(path, len(boxes), 'members', len(tri), 'faces; crossing, 160 rises, ringing circuit and light well clear')
    sheet = Image.new('RGB', (1800, 1890), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [.75,.43,-1], [0,24,1], 114, None),
        ('crown', [-.6,.28,-1], [0,42,5.7], 56, None),
        ('interior', [.14,-.12,-1], [0,32,5.7], 21, (2,5.7)),
        ('section', [0,0,-1], [3,29,5.7], 99, (2,6.48)),
        ('stair', [.06,.08,-1], [9,19,6], 22, (2,6.45)),
        ('well', [.22,-1,-.27], [0,37,5.7], 18, None),
    ]):
        keep = slice(None) if i==0 else tri[:,:,2].mean(1)>-2
        if name=='well':
            keep &= tri[:,:,1].min(1)>30
        im = view(tri[keep], rgb[keep], eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'lucerna-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'GOTHIC CATHEDRAL   /   LUCERNA    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'lucerna.png')


if __name__ == '__main__':
    main()
