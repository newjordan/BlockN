"""OPENBLAS_NUM_THREADS=1 python -m scripts.naustathmos_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.byzantine import Church, choir_clear
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'naustathmos.glb'
    expected = None
    request = BuildRequest(product='byzantine-church', variant='five-dome', detail='concept',
                           width=26, height=35, depth=40, bays=16, parameters={"triconch": True, 'naustathmos': True})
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
    from core.architecture.naustathmos import faults, route
    from core.architecture.meteora import west
    z = west(c)
    errors = list(faults(tri,z))
    assert not errors, errors[:3]
    print(path,len(boxes),'members',len(tri),'faces; roads clear;',len(list(route())),'route samples')
    sheet = Image.new('RGB', (1800, 2520), '#282b31')
    mid = tri.mean(1)
    court = tri[:,:,2].max(1) < z-2
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [-.8,.65,-1], [0,11,z-7], 135, None),
        ('docks', [.2,2,-1], [0,4,z-34], 89, None),
        ('interior', [-1,.21,-.65], [0,17.5,z-55], 20, (0,0)),
        ('section', [-1,.06,0], [16,7,z-34], 66, (0,16)),
        ('crossing', [.21,.32,-1], [0,10,z-55], 70, None),
        ('frames', [.45,.55,-1], [16,3,z-33], 29, None),
        ('sluice', [.23,.39,1], [0,8,z-44], 36, None),
        ('exchange', [.55,.6,1], [0,16,z-55], 23, None),
    ]):
        u = mid[:,2]-z
        keep = [slice(None), court, (abs(mid[:,0])<5)&(u<-50),
                court&(mid[:,0]<22),u<-40,(u>-43)&(u<-23)&(mid[:,0]>10)&(mid[:,0]<22),
                (u<-39)&(u>-49),u<-51][i]
        im = view(tri[keep], rgb[keep], eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'naustathmos-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'BYZANTINE   /   NAUSTATHMOS    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'naustathmos.png')


if __name__ == '__main__':
    main()
