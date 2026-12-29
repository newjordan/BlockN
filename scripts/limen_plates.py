"""OPENBLAS_NUM_THREADS=1 python -m scripts.limen_plates [--reload]"""
from pathlib import Path
import sys
import numpy as np

from core.architecture import BuildRequest, build
from core.architecture.byzantine import Church, choir_clear
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'limen.glb'
    expected = None
    request = BuildRequest(product='byzantine-church', variant='five-dome', detail='concept',
                           width=26, height=35, depth=40, bays=16, parameters={"triconch": True, 'limen': True})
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
    from core.architecture.limen import faults, route, DATUM, BRONZE, WATER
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
    tower = (d>=42)&(abs(x)<8.1)
    theatre = (x>3)&(d<41)
    for j in range(3):
        wash((abs(x+10)<3.5)&(abs(d-13-10*j)<4.5)&(abs(y-6.15+2*j)<.25),WATER)
        if j<2:
            wash((abs(x+10)<1)&(abs(d-18-10*j)<.65)&(y>4.4-2*j),WATER)
    wash((abs(x+16)<1)&(abs(d-28)<24.5)&(abs(y-10.7)<.2),WATER)
    wash((abs(x+13.8)<1.3)&(abs(d-11)<1)&(y>6.4),WATER)
    wash(tower&(y>23)&(y<27)&(x*x+(d-50)**2<5),(255,139,26))
    wash(tower&(y>21)&(y<23)&(abs(x)<3),BRONZE)
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [.95,.68,-1], [3,9,z-13], 148, None),
        ('viaduct', [-1,.27,-.31], [-16,4,z-28], 77, None),
        ('interior', [.3,-.23,-1], [0,19,z-50], 47, None),
        ('section', [1,.02,0], [0,10,z-28], 74, None),
        ('theatre', [-1,.74,-.32], [17,2,z-21], 49, None),
        ('cistern', [1,.63,-.46], [-10,4,z-22], 44, None),
        ('lantern', [.53,.25,-1], [0,24,z-50], 27, None),
        ('stairs', [-1,.45,-.27], [23,3,z-21], 23, None),
    ]):
        keep = [slice(None),(x<-14)&(d>-4),tower&(d<=50.1),(d>0)&(x<=0),theatre,
                (x<-3)&(d<41),tower&(y>15),theatre&(x>14)][i]
        im = view(tri[keep], rgb[keep], eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'limen-{name}.png')
        px, py = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (px, py))
        ImageDraw.Draw(sheet).text((px+16, py+603), f'BYZANTINE   /   LIMEN    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'limen.png')
    sheet.resize((630,882),Image.Resampling.LANCZOS).save(OUT / "limen-preview.png")


if __name__ == '__main__':
    main()
