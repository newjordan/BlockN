"""OPENBLAS_NUM_THREADS=1 python -m scripts.loutra_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.byzantine import Church, choir_clear
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'loutra.glb'
    expected = None
    request = BuildRequest(product='byzantine-church', variant='five-dome', detail='concept',
                           width=26, height=35, depth=40, bays=16, parameters={"triconch": True, 'loutra': True})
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
    from core.architecture.loutra import faults, route
    from core.architecture.meteora import west
    z = west(c)
    errors = list(faults(tri,z))
    assert not errors, errors[:3]
    print(path,len(boxes),'members',len(tri),'faces; roads clear;',len(list(route())),'route samples')
    sheet = Image.new('RGB', (1800, 2520), '#282b31')
    mid = tri.mean(1)
    court = tri[:,:,2].max(1) < z-2
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [-.77,.84,-1], [0,10,z-40], 173, None),
        ('ascent', [.38,.94,-1], [0,9,z-43], 87, None),
        ('interior', [.17,-.28,-1], [0,18,z-72], 28, None),
        ('section', [0,.04,-1], [0,14,z-72], 46, None),
        ('plunge', [-.58,.55,-1], [0,6,z-20], 32, None),
        ('hypocaust', [.36,.29,-1], [0,6,z-72], 33, None),
        ('aqueduct', [.14,.32,-1], [0,11,z-80], 134, None),
        ('tepidarium', [.57,.56,1], [0,9,z-46], 34, None),
    ]):
        d,x,y = z-mid[:,2],mid[:,0],mid[:,1]
        keep = [slice(None),court&(d<78),(d>65)&(d<72.1)&(abs(x)<6)&(y>9),
                (d>62)&(d<72.1),(d>10)&(d<30),(d>62)&(d<78)&(y<9.4),
                (d>77.6)|(abs(x)>49),(d>36)&(d<56)][i]
        im = view(tri[keep], rgb[keep], eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'loutra-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'BYZANTINE   /   LOUTRA    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'loutra.png')
    sheet.resize((630,882),Image.Resampling.LANCZOS).save(OUT / "loutra-preview.png")


if __name__ == '__main__':
    main()
