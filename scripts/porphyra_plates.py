"""OPENBLAS_NUM_THREADS=1 python -m scripts.porphyra_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.byzantine import Church, choir_clear
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'porphyra.glb'
    expected = None
    request = BuildRequest(product='byzantine-church', variant='five-dome', detail='concept',
                           width=26, height=35, depth=40, bays=16, parameters={"triconch": True, 'porphyra': True})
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
    from core.architecture.porphyra import faults, route
    from core.architecture.meteora import west
    z = west(c)
    errors = list(faults(tri,z))
    assert not errors, errors[:3]
    print(path,len(boxes),'members',len(tri),'faces; roads clear;',len(list(route())),'route samples')
    sheet = Image.new('RGB', (1800, 2520), '#282b31')
    mid = tri.mean(1)
    court = tri[:,:,2].max(1) < z-2
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [-.78,.86,-.62], [0,9,z-51], 210, None),
        ('terraces', [.46,1,-1], [0,6,z-73], 100, None),
        ('interior', [.18,-.22,-1], [0,14.7,z-26], 19, None),
        ('section', [0,.05,-1], [0,10,z-34], 37, None),
        ('vats', [.65,.78,-1], [9,10,z-74], 23, None),
        ('port', [-.42,.85,-1], [0,4,z-127], 69, None),
        ('aqueduct', [.2,.36,-1], [0,11,z-48], 117, None),
        ('hall', [-.52,.81,1], [0,13,z-34], 46, None),
    ]):
        d,x = z-mid[:,2],mid[:,0]
        keep = [slice(None),court&(d>49)&(d<105),(d>22)&(d<26.15)&(abs(x)<4)&(mid[:,1]>9),(d>22)&(d<34.1),
                (d>68)&(d<81)&(x>0),(d>104),(d>46)&(d<52),
                (d>21)&(d<46)&(mid[:,1]>9)][i]
        im = view(tri[keep], rgb[keep], eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'porphyra-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'BYZANTINE   /   PORPHYRA    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'porphyra.png')
    sheet.resize((630,882),Image.Resampling.LANCZOS).save(OUT / "porphyra-preview.png")


if __name__ == '__main__':
    main()
