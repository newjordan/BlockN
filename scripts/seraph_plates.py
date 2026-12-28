"""OPENBLAS_NUM_THREADS=1 python -m scripts.seraph_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.seraph import faults
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'seraph.glb'
    request = BuildRequest(product='gothic-cathedral', detail='concept', parameters={'organ':True})
    from core.architecture.cathedral import Cathedral
    z = Cathedral(request).cross
    expected = None
    if '--reload' not in sys.argv:
        result = build(request)
        assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status != 'pass']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    errors = list(faults(tri,z))
    assert not errors, errors[:4]
    print(path, len(boxes), 'members', len(tri), 'faces; procession, 60 rises, loft and pump rooms clear')
    sheet = Image.new('RGB', (1800, 1890), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [1,.61,-1], [16,19,1], 114, None),
        ('choir', [1,.61,-1], [32,11,z-2], 47, None),
        ('interior', [-.12,.04,-1], [32,12,z], 23, (2,z-8)),
        ('section', [0,0,-1], [32,12,z], 41, (2,z+.3)),
        ('pipes', [.22,.12,-1], [32,12,z+2], 21, (2,z-.7)),
        ('bellows', [-1,.5,-.3], [41,9,z+5], 14, (0,38.5)),
    ]):
        mid = tri.mean(1)
        keep = slice(None) if i==0 else mid[:,0]>18
        if name=='bellows':
            keep &= (mid[:,1]<11.3)&(mid[:,2]>z+2.3)
        im = view(tri[keep], rgb[keep], eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'seraph-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'GOTHIC CATHEDRAL   /   SERAPH    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'seraph.png')


if __name__ == '__main__':
    main()
