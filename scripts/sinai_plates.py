"""OPENBLAS_NUM_THREADS=1 python -m scripts.sinai_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.byzantine import Church, choir_clear
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'sinai.glb'
    expected = None
    request = BuildRequest(product='byzantine-church', variant='five-dome', detail='concept',
                           width=26, height=35, depth=40, bays=16, parameters={"triconch": True, 'sinai': True})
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
    from core.architecture.sinai import faults, route
    from core.architecture.meteora import west
    z = west(c)
    errors = list(faults(tri,z))
    assert not errors, errors[:3]
    print(path,len(boxes),'members',len(tri),'faces; roads clear;',len(list(route())),'route samples')
    sheet = Image.new('RGB', (1800, 1890), '#282b31')
    mid = tri.mean(1)
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [-.76,.53,-1], [0,28,z-3], 143, None),
        ('ascent', [.25,.75,-1], [0,20,z-23], 93, None),
        ('interior', [.35,.26,-1], [-12,21,z-24], 19, (2,z-24)),
        ('section', [-1,.08,0], [0,31,z-3], 120, (0,0)),
        ('aqueduct', [.19,.28,-1], [0,12,z-45], 66, None),
        ('summit', [-.6,.44,-1], [0,45,z+8], 86, None),
    ]):
        keep = [slice(None), (mid[:,2]>z-41)&(mid[:,2]<z-8.01),
                (mid[:,0]<-8)&(mid[:,2]<z-20), slice(None),
                mid[:,2]<z-41, mid[:,1]>30][i]
        im = view(tri[keep], rgb[keep], eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'sinai-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'BYZANTINE   /   SINAI    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'sinai.png')


if __name__ == '__main__':
    main()
