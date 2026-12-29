"""OPENBLAS_NUM_THREADS=1 python -m scripts.pyrsos_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.byzantine import Church, choir_clear
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'pyrsos.glb'
    expected = None
    request = BuildRequest(product='byzantine-church', variant='five-dome', detail='concept',
                           width=26, height=35, depth=40, bays=16, parameters={"triconch": True, 'pyrsos': True})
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
    from core.architecture.pyrsos import faults, route
    from core.architecture.meteora import west
    z = west(c)
    errors = list(faults(tri,z))
    assert not errors, errors[:3]
    print(path,len(boxes),'members',len(tri),'faces; roads clear;',len(list(route())),'route samples')
    sheet = Image.new('RGB', (1800, 2520), '#282b31')
    mid = tri.mean(1)
    d,x,y = z-mid[:,2],mid[:,0],mid[:,1]
    for i, (name, eye, center, span, keep) in enumerate([
        ('exterior', [-.8,.74,-1], [0,13,z-14], 183, slice(None)),
        ('bridge', [.25,.32,1], [0,12,z-22], 138, (d>1)&(d<43)),
        ('interior', [.14,-.22,-1], [0,33,z-54], 32, (d>42.9)&(d<54.1)&(y>24)),
        ('section', [1,.02,0], [0,21,z-34], 82, (x<.1)&(x>-12)&(d>.1)),
        ('helix', [.48,.47,-1], [0,20,z-54], 72, d>42.9),
        ('tanks', [.42,1,1], [18,6,z-20], 64, (d>1)&(d<43)&(x>0)&(x<37)&(y<10)),
        ('soffit', [.3,-1,.4], [0,36,z-54], 20, (d>43)&(y>29)),
        ('landing', [.3,.83,1], [0,23,z-54], 29, (d>43)&(y<27)&(y>17)),
    ]):
        im = view(tri[keep], rgb[keep], eye, center, span, (1800, 1200), None)
        im.save(OUT / f'pyrsos-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'BYZANTINE   /   PYRSOS    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'pyrsos.png')
    sheet.resize((630,882),Image.Resampling.LANCZOS).save(OUT / "pyrsos-preview.png")


if __name__ == '__main__':
    main()
