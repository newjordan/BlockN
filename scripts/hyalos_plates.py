"""OPENBLAS_NUM_THREADS=1 python -m scripts.hyalos_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.byzantine import Church, choir_clear
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'hyalos.glb'
    expected = None
    request = BuildRequest(product='byzantine-church', variant='five-dome', detail='concept',
                           width=26, height=35, depth=40, bays=16, parameters={"triconch": True, 'hyalos': True})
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
    from core.architecture.hyalos import faults, route
    from core.architecture.meteora import west
    z = west(c)
    errors = list(faults(tri,z))
    assert not errors, errors[:3]
    print(path,len(boxes),'members',len(tri),'faces; roads clear;',len(list(route())),'route samples')
    sheet = Image.new('RGB', (1800, 2520), '#282b31')
    mid = tri.mean(1)
    court = tri[:,:,2].max(1) < z-2
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [-1,.85,-.46], [0,9,z-44], 173, None),
        ('kilns', [.56,.82,1], [0,7,z-35], 88, None),
        ('interior', [-.32,.26,-1], [0,13,z-70], 21, None),
        ('section', [-1,.08,0], [0,10,z-61], 91, (0,0)),
        ('gallery', [.65,.42,1], [-10,4,z-18], 22, None),
        ('furnace', [-1,.45,.36], [10,15,z-48], 38, (0,10.5)),
        ('aqueduct', [.84,.35,-1], [0,9,z-87], 69, None),
        ('exchange', [-.52,.83,-1], [0,14,z-70], 49, None),
    ]):
        d,x = z-mid[:,2],mid[:,0]
        keep = [slice(None),court&(d<58),(d>66)&(d<72)&(abs(x)<4),court,
                (d>10)&(d<26)&(x<-6.1)&(mid[:,1]<6),(d>42)&(d<58)&(x>6),(d>58.01)&(abs(x)<12.6),
                (d>58)&(d<82)&(mid[:,1]>9)&(abs(x)<12.6)][i]
        im = view(tri[keep], rgb[keep], eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'hyalos-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'BYZANTINE   /   HYALOS    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'hyalos.png')
    sheet.resize((630,882),Image.Resampling.LANCZOS).save(OUT / "hyalos-preview.png")


if __name__ == '__main__':
    main()
