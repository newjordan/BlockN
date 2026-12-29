"""OPENBLAS_NUM_THREADS=1 python -m scripts.loge_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.loge import faults, route
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'loge.glb'
    request = BuildRequest(product='gothic-cathedral', detail='concept', parameters={'loge':True})
    z = -23.648
    expected = None
    if '--reload' not in sys.argv:
        result = build(request)
        assert result.quality.status == 'pass', [(c.code,str(c)[:450]) for c in result.quality.checks if c.status != 'pass']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    errors = list(faults(tri))
    assert not errors, errors[:4]
    print(path, len(boxes), 'members', len(tri), 'faces; ', len(list(route())), 'circulation samples clear')
    sheet = Image.new('RGB', (1800, 2520), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [.46,.55,-1], [27,14,-9], 138, None),
        ('crane', [.66,.36,-1], [59,15,z-14], 38, None),
        ('interior', [-1,.13,.22], [61,6,z], 30, (0,53)),
        ('section', [0,.06,-1], [43,14,z], 74, (2,z)),
        ('tracing', [.01,1,-.05], [59,13,z], 22, None),
        ('crossing', [.26,.35,-1], [28,9,z], 43, None),
        ('wheel', [0,.09,-1], [59,17,z-12], 14, None),
        ('stair', [-.45,.43,1], [59,13,z], 56, None),
    ]):
        mid = tri.mean(1)
        keep = slice(None) if i==0 else mid[:,0]>7
        if i in (1,2,4,6,7):
            keep &= mid[:,0]>=43
        if i==2:
            keep &= mid[:,1]<13
        if i==4:
            keep &= mid[:,1]<14
        if i==6:
            keep &= mid[:,2]>z-14
        im = view(tri[keep], rgb[keep], eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'loge-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'GOTHIC CATHEDRAL   /   LA LOGE    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'loge.png')


if __name__ == '__main__':
    main()
