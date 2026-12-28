"""OPENBLAS_NUM_THREADS=1 python -m scripts.thermae_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.byzantine import Church, choir_clear
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'thermae.glb'
    expected = None
    request = BuildRequest(product='byzantine-church', variant='five-dome', detail='concept',
                           width=26, height=35, depth=40, bays=16, parameters={"triconch": True, 'thermae': True})
    if '--reload' not in sys.argv:
        result = build(request)
        assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status == 'fail']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    c = Church(request)
    c.plan()
    assert choir_clear(c, boxes)
    from core.architecture.thermae import faults, route
    from core.architecture.thermae import origin
    z = origin(c)
    errors = list(faults(tri,z))
    assert not errors, errors[:3]
    print(path,len(boxes),'members',len(tri),'faces; bath clear;',len(list(route())),'route samples')
    sheet = Image.new('RGB', (1800, 1890), '#282b31')
    mid = tri.mean(1)
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [-1,.62,-.63], [0,11,z+8], 110, None),
        ('fortress', [.42,.48,-1], [0,9,z-2], 51, None),
        ('interior', [.09,.24,-1], [0,8,z], 22, (2,z-1)),
        ('section', [0,0,-1], [0,10,z], 39, (2,z)),
        ('hypocaust', [.32,.24,-1], [1,2,z-8], 15, None),
        ('header', [-.52,.84,-1], [13,9,z-5], 21, None),
    ]):
        keep = slice(None) if i==0 else (mid[:,2]<z+11)&(mid[:,2]>z-15)
        if i==4:
            keep &= mid[:,1]<4
        if i==5:
            keep &= mid[:,0]>8.5
        im = view(tri[keep], rgb[keep], eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'thermae-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'BYZANTINE   /   ZEUXIPPOS    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'thermae.png')


if __name__ == '__main__':
    main()
