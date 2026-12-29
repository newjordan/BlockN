"""OPENBLAS_NUM_THREADS=1 python -m scripts.prokonnesos_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.byzantine import Church, choir_clear
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'prokonnesos.glb'
    expected = None
    request = BuildRequest(product='byzantine-church', variant='five-dome', detail='concept',
                           width=26, height=35, depth=40, bays=16, parameters={"triconch": True, 'prokonnesos': True})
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
    from core.architecture.prokonnesos import faults, route
    from core.architecture.meteora import west
    z = west(c)
    errors = list(faults(tri,z))
    assert not errors, errors[:3]
    print(path,len(boxes),'members',len(tri),'faces; roads clear;',len(list(route())),'route samples')
    sheet = Image.new('RGB', (1800, 2520), '#282b31')
    mid = tri.mean(1)
    court = tri[:,:,2].max(1) < z-2
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [-1,.88,-.61], [0,11,z-17], 154, None),
        ('quay', [.45,.85,1], [0,4,z-24], 94, None),
        ('interior', [-.45,.24,-1], [0,16,z-70], 22, None),
        ('section', [-1,.07,0], [0,9,z-57], 74, (0,0)),
        ('gallery', [.5,.68,1], [0,6,z-46], 30, None),
        ('gang', [-.55,.51,1], [5,6,z-49], 12, None),
        ('aqueduct', [.84,.35,-1], [0,10,z-74], 56, None),
        ('gate', [1,.38,-.64], [31,4,z-18], 32, None),
    ]):
        u,x = mid[:,2]-z,mid[:,0]
        shop = (u>-58)&(u<-42)
        keep = [slice(None),court,(u<-66)&(u>-71)&(abs(x)<6),court,
                shop&(abs(x)<9),shop&(x>2)&(x<9),u<-59,x>14][i]
        im = view(tri[keep], rgb[keep], eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'prokonnesos-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'BYZANTINE   /   PROKONNESOS    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'prokonnesos.png')
    sheet.resize((630,882),Image.Resampling.LANCZOS).save(OUT / "prokonnesos-preview.png")


if __name__ == '__main__':
    main()
