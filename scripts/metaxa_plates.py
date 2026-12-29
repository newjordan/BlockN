"""OPENBLAS_NUM_THREADS=1 python -m scripts.metaxa_plates [--reload]"""
from pathlib import Path
import sys
import numpy as np

from core.architecture import BuildRequest, build
from core.architecture.byzantine import Church, choir_clear
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'metaxa.glb'
    expected = None
    request = BuildRequest(product='byzantine-church', variant='five-dome', detail='concept',
                           width=26, height=35, depth=40, bays=16, parameters={"triconch": True, 'metaxa': True})
    if '--reload' not in sys.argv:
        result = build(request)
        assert result.quality.status == 'pass', [(c.code,c.message) for c in result.quality.checks if c.status == 'fail']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    counts = []
    tri, rgb, boxes = geometry(path, face_counts=counts)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    c = Church(request)
    c.plan()
    assert choir_clear(c, boxes)
    from core.architecture.metaxa import faults, route, DATUM, DYES, WATER
    from core.architecture.meteora import west
    z = west(c)
    errors = list(faults(tri,z))
    assert not errors, errors[:3]
    print(path,len(boxes),'members',len(tri),'faces; roads clear;',len(list(route())),'route samples')
    sheet = Image.new('RGB', (1800, 2520), '#282b31')
    tri[:,:,1] -= DATUM
    # Cut by member centres, not individual faces. Tint the reload as a process diagram.
    mid = np.repeat(boxes.mean(1),counts,axis=0)-[0,DATUM,0]
    d,x,y = z-mid[:,2],mid[:,0],mid[:,1]
    def wash(mask,color):
        rgb[mask] = rgb[mask].mean(1)[:,None]*np.array(color[:3])/160
    for j in range(3):
        for side in (-1,1):
            wash((abs(x-8*side)<4.5)&(abs(d-60-12*j)<3.5)&(y>-1.6-2*j),DYES[(j+side)%3])
        wash((abs(d-10-10*j)<3)&(abs(abs(x)-3)<.9)&(abs(y-2)<.1),DYES[j])
    for k in range(6):
        wash((abs(x-11.5-k)<.1)&(abs(d-44)<.1)&(abs(y-2.5)<.1),DYES[k%3])
    wash(((abs(d-47.5)<.5)&(abs(y-5.55)<.16))|
         ((abs(x-8)<1.5)&(d>45.3)&(d<47)&(y>3.9)),WATER)
    bridge = (d>4.45)&(d<35.51)
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [-.89,.68,-1], [0,6,z-28], 165, None),
        ('bridge', [1,.25,-.38], [0,4,z-20], 57, None),
        ('interior', [.22,-.22,-1], [0,10.5,z-19], 36, None),
        ('section', [1,.015,0], [0,4,z-20], 56, (0,0)),
        ('dyes', [-.45,.8,-1], [0,-3,z-69], 55, None),
        ('mill', [.38,.46,1], [11,2.6,z-45], 19, None),
        ('aqueduct', [.16,.34,-1], [0,2,z-47], 103, None),
        ('looms', [-1,.29,-.32], [3,2,z-20], 10, None),
    ]):
        keep = [slice(None),bridge,bridge&(d<21)&(d>12)&(y>=0),bridge,
                (d>52),(d>39)&(d<49)&(x>4)&(x<19)&(y>=0),
                (d>36)&(d<52),(d>15.5)&(d<24.5)&(x>0)&(y>=0)][i]
        im = view(tri[keep], rgb[keep], eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'metaxa-{name}.png')
        px, py = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (px, py))
        ImageDraw.Draw(sheet).text((px+16, py+603), f'BYZANTINE   /   METAXA    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'metaxa.png')
    sheet.resize((630,882),Image.Resampling.LANCZOS).save(OUT / "metaxa-preview.png")


if __name__ == '__main__':
    main()
