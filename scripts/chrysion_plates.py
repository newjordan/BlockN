"""OPENBLAS_NUM_THREADS=1 python -m scripts.chrysion_plates [--reload]"""
from pathlib import Path
import sys
import numpy as np

from core.architecture import BuildRequest, build
from core.architecture.byzantine import Church, choir_clear
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'chrysion.glb'
    expected = None
    request = BuildRequest(product='byzantine-church', variant='five-dome', detail='concept',
                           width=26, height=35, depth=40, bays=16, parameters={"triconch": True, 'chrysion': True})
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
    from core.architecture.chrysion import faults, route, DATUM, BRONZE, WATER, DYES
    from core.architecture.meteora import west
    z = west(c)-2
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
    guild = (d>=40)&(abs(x)<10.1)
    vats = (x<-15.5)&(d>5)
    arcade = (x>=-15.5)&(x<-12.5)&(d>5)
    for j in range(4):
        h = 6.4-2*j
        for n in range(3):
            wash(((x+18+4*n)**2+(d-10-10*j)**2<1.41**2)&(abs(y-h-.585)<.6),DYES[(n+j)%3])
        wash(arcade&(abs(x+14)<1)&(abs(d-11-10*j)<5)&(abs(y-h-.15)<.16),WATER)
        if j<3:
            wash(arcade&(abs(x+14)<1)&(abs(d-16.1-10*j)<.11)&(abs(y-h+.7)<1),WATER)
    for j in range(7):
        for k in range(3):
            delta = abs(d-3.3-5*j-1.2*k)
            mask = (abs(abs(x)-5.55)<.1)&(delta<.5)&(y>1.5)&(y<6)
            wash(mask&(delta<.32),DYES[(k+j)%3])
            wash(mask&(delta>.32),BRONZE)
    wash(guild&(y>26.4)&((np.arctan2(51-d,x)%(np.pi/6))<np.pi/36),BRONZE)
    for i, (name, eye, center, span, keep) in enumerate([
        ('exterior', [-.91,.65,-1], [-6,9,z-13], 156, slice(None)),
        ('exchange', [.76,.38,-1], [0,13,z-51], 71, d>37),
        ('interior', [.28,-.27,-1], [0,19,z-51], 45, guild&(d<52)&(y>8)),
        ('section', [1,.03,0], [0,12,z-32], 76, (d>0)&(x<=0)&(x>-12)),
        ('market', [-1,.21,-.42], [5,3,z-19], 42, (x>=0)&(d>0)&(d<39)),
        ('rinse', [1,.34,-.36], [-14,2,z-26], 51, arcade),
        ('vats', [.7,1,-.46], [-21,2,z-25], 63, (x<-7)&(d>5)),
        ('ford', [-.33,.68,-1], [-16,1,z-36], 23, (x<-7)&(d>26)),
    ]):
        im = view(tri[keep], rgb[keep], eye, center, span, (1800, 1200), None)
        im.save(OUT / f'chrysion-{name}.png')
        px, py = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (px, py))
        ImageDraw.Draw(sheet).text((px+16, py+603), f'BYZANTINE   /   CHRYSION    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'chrysion.png')
    sheet.resize((630,882),Image.Resampling.LANCZOS).save(OUT / "chrysion-preview.png")


if __name__ == '__main__':
    main()
