"""OPENBLAS_NUM_THREADS=1 python -m scripts.halyke_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.byzantine import Church, choir_clear
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'halyke.glb'
    expected = None
    request = BuildRequest(product='byzantine-church', variant='five-dome', detail='concept',
                           width=26, height=35, depth=40, bays=16, parameters={"triconch": True, 'halyke': True})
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
    from core.architecture.halyke import faults, route
    from core.architecture.meteora import west
    z = west(c)
    errors = list(faults(tri,z))
    assert not errors, errors[:3]
    print(path,len(boxes),'members',len(tri),'faces; roads clear;',len(list(route())),'route samples')
    sheet = Image.new('RGB', (1800, 1890), '#282b31')
    mid = tri.mean(1)
    court = tri[:,:,2].max(1) < z-2
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [-.85,.68,-1], [0,11,z-6], 122, None),
        ('terraces', [.33,1.55,-1], [0,5,z-27], 89, None),
        ('interior', [-1,.14,-.3], [2,5.6,z-8], 24, (0,-8)),
        ('section', [-1,.06,0], [0,9,z-26], 65, (0,0)),
        ('spillway', [.36,.46,1], [0,8,z-41], 38, None),
        ('exchange', [.45,.55,-1], [0,4,z-8], 38, None),
    ]):
        keep = [slice(None), court, (mid[:,0]<12)&court,
                court,mid[:,2]<z-24,court&(mid[:,2]>z-16)][i]
        im = view(tri[keep], rgb[keep], eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'halyke-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'BYZANTINE   /   HALYKE    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'halyke.png')


if __name__ == '__main__':
    main()
