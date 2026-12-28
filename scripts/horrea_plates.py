"""OPENBLAS_NUM_THREADS=1 python -m scripts.horrea_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.byzantine import Church, choir_clear
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'horrea.glb'
    expected = None
    request = BuildRequest(product='byzantine-church', variant='five-dome', detail='concept',
                           width=26, height=35, depth=40, bays=16, parameters={"triconch": True, 'horrea': True})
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
    from core.architecture.horrea import faults, route
    from core.architecture.horrea import origin
    z = origin(c)
    errors = list(faults(tri,z))
    assert not errors, errors[:3]
    print(path,len(boxes),'members',len(tri),'faces; roads clear;',len(list(route())),'route samples')
    sheet = Image.new('RGB', (1800, 1890), '#282b31')
    mid = tri.mean(1)
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [-.72,.68,-1], [0,13,z-20], 134, None),
        ('basin', [.16,.48,-1], [0,13,z-38], 85, None),
        ('interior', [.35,.28,-1], [20,22,z-52], 24, (2,z-52)),
        ('section', [-1,.08,0], [20,14,z-35], 57, (0,20)),
        ('bridge', [.24,.23,-1], [0,9,z-64], 65, None),
        ('spiral', [.72,.57,-1], [20,12,z-35], 40, None),
    ]):
        keep = [slice(None), mid[:,2]<z-3,
                (mid[:,0]>11)&(mid[:,2]<z-44), mid[:,2]<z-8,
                mid[:,2]<z-60, (mid[:,0]>11)&(mid[:,0]<29)&(abs(mid[:,2]-z+35)<8)][i]
        im = view(tri[keep], rgb[keep], eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'horrea-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'BYZANTINE   /   ANNONARIA    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'horrea.png')


if __name__ == '__main__':
    main()
