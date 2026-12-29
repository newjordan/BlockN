"""OPENBLAS_NUM_THREADS=1 python -m scripts.pege_plates [--reload]"""
from pathlib import Path
import sys
import numpy as np

from core.architecture import BuildRequest, build
from core.architecture.byzantine import Church, choir_clear
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'pege.glb'
    expected = None
    request = BuildRequest(product='byzantine-church', variant='five-dome', detail='concept',
                           width=26, height=35, depth=40, bays=16, parameters={"triconch": True, 'pege': True})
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
    from core.architecture.pege import faults, route, DATUM, BRONZE, WATER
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
    hall = (d>36)&(d<60)
    stairs = (d>0)&(d<36)
    wash(hall&(x*x+(d-48)**2<9)&(y<-5),WATER)
    wash((abs(d-63)<.5)&(abs(y-2.05)<.16),WATER)
    for j in range(3):
        wash(((abs(x)-6)**2+(d-2-12*j)**2<4)&(y>-2-2*j),BRONZE)
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [-.86,.64,-1], [0,6,z-23], 149, None),
        ('arcade', [.2,.33,-1], [0,0,z-63], 93, None),
        ('interior', [.42,-.19,-1], [0,4,z-48], 39, None),
        ('section', [1,.015,0], [0,1,z-32], 77, None),
        ('shells', [1,.51,-.42], [0,5,z-48], 42, None),
        ('furnaces', [.93,.53,-.38], [0,1,z-18], 53, None),
        ('hypocaust', [1,.12,-.33], [0,-4,z-19], 16, None),
        ('kettle', [-.7,.3,-1], [6,0,z-14], 17, None),
    ]):
        keep = [slice(None),d>60,hall&(d<48.1)&(y>-6),(d>0)&(x<=0),hall&(x<=0)&(y>-6),
                stairs,(d>12)&(d<24)&(x>0)&(y>-6)&(y<-3.5),
                (x>3)&(d>12)&(d<18)&(y>-6)][i]
        im = view(tri[keep], rgb[keep], eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'pege-{name}.png')
        px, py = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (px, py))
        ImageDraw.Draw(sheet).text((px+16, py+603), f'BYZANTINE   /   PEGE    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'pege.png')
    sheet.resize((630,882),Image.Resampling.LANCZOS).save(OUT / "pege-preview.png")


if __name__ == '__main__':
    main()
