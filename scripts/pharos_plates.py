"""OPENBLAS_NUM_THREADS=1 python -m scripts.pharos_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.byzantine import Church, choir_clear
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'pharos.glb'
    expected = None
    request = BuildRequest(product='byzantine-church', variant='five-dome', detail='concept',
                           width=26, height=35, depth=40, bays=16, parameters={"triconch": True, 'harbour': True, 'pharos': True})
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
    from core.architecture.pharos import faults, route
    from core.architecture.harbour import faults as quay
    z = (c.z0-c.narthex-c.outer-c.z1-c.rb)/2-50
    assert not list(quay(c,boxes))
    errors = list(faults(tri,z))
    assert not errors, errors[:3]
    print(path,len(boxes),'members',len(tri),'faces; gate clear;',len(list(route())),'route samples')
    sheet = Image.new('RGB', (1800, 1890), '#282b31')
    mid = tri.mean(1)
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [-1,.52,-.63], [0,17,z+39], 124, None),
        ('gate', [.42,.26,-1], [0,20,z], 78, None),
        ('interior', [.08,.2,-1], [7,5.8,z], 12, (2,z-5)),
        ('section', [0,0,-1], [0,22,z], 72, (2,z)),
        ('ascent', [.2,.32,-1], [0,19,z-5], 23, (2,z-6.48)),
        ('beacon', [.55,.42,-1], [0,38,z], 20, None),
    ]):
        keep = slice(None) if i==0 else mid[:,2]<z+10
        if i==4:
            keep &= mid[:,2]<z-3.95
        im = view(tri[keep], rgb[keep], eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'pharos-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'BYZANTINE   /   PHAROS    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'pharos.png')


if __name__ == '__main__':
    main()
