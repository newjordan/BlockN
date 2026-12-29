"""OPENBLAS_NUM_THREADS=1 python -m scripts.gnapheion_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.byzantine import Church, choir_clear
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'gnapheion.glb'
    expected = None
    request = BuildRequest(product='byzantine-church', variant='five-dome', detail='concept',
                           width=26, height=35, depth=40, bays=16, parameters={"triconch": True, 'gnapheion': True})
    if '--reload' not in sys.argv:
        result = build(request)
        assert result.quality.status == 'pass', [(c.code,c.message) for c in result.quality.checks if c.status == 'fail']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    c = Church(request)
    c.plan()
    assert choir_clear(c, boxes)
    from core.architecture.gnapheion import faults, route
    from core.architecture.meteora import west
    z = west(c)
    errors = list(faults(tri,z))
    assert not errors, errors[:3]
    print(path,len(boxes),'members',len(tri),'faces; roads clear;',len(list(route())),'route samples')
    sheet = Image.new('RGB', (1800, 2520), '#282b31')
    mid = tri.mean(1)
    court = tri[:,:,2].max(1) < z-2
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [-1,.75,-.58], [0,13,z-15], 141, None),
        ('cascade', [.32,1,1], [0,9,z-38], 108, None),
        ('interior', [-.45,.24,-1], [0,20,z-70], 23, None),
        ('section', [-1,.07,0], [0,11,z-40], 79, (0,0)),
        ('batteries', [.5,.68,1], [0,7,z-35], 30, None),
        ('cams', [-.55,.51,1], [5,7,z-36], 15, None),
        ('exchange', [.44,.26,-1], [0,14,z-69], 51, None),
        ('wheel', [1,.28,.36], [0,6,z-33], 12, None),
    ]):
        u,x = mid[:,2]-z,mid[:,0]
        shop = (u>-42)&(u<-26)
        keep = [slice(None),court,(u<-66)&(u>-71)&(abs(x)<6),court,
                shop&(abs(x)<9),shop&(x>2)&(x<9),u<-59,shop&(abs(x)<1.6)][i]
        im = view(tri[keep], rgb[keep], eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'gnapheion-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'BYZANTINE   /   GNAPHEION    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'gnapheion.png')
    sheet.resize((630,882),Image.Resampling.LANCZOS).save(OUT / "gnapheion-preview.png")


if __name__ == '__main__':
    main()
