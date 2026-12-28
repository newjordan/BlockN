"""OPENBLAS_NUM_THREADS=1 python -m scripts.naumachia_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.byzantine import Church, choir_clear
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'naumachia.glb'
    expected = None
    request = BuildRequest(product='byzantine-church', variant='five-dome', detail='concept',
                           width=26, height=35, depth=40, bays=16, parameters={"triconch": True, 'naumachia': True})
    if '--reload' not in sys.argv:
        result = build(request)
        assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status == 'fail']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    c = Church(request)
    c.plan()
    assert choir_clear(c, boxes)
    from core.architecture.naumachia import faults, route
    from core.architecture.meteora import west
    z = west(c)-36
    errors = list(faults(tri,z))
    assert not errors, errors[:3]
    print(path,len(boxes),'members',len(tri),'faces; roads clear;',len(list(route())),'route samples')
    sheet = Image.new('RGB', (1800, 1890), '#282b31')
    mid = tri.mean(1)
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [-.86,.6,-1], [0,14,z+10], 138, None),
        ('cavea', [.5,1.5,.65], [0,6,z], 100, None),
        ('interior', [-1,.11,.14], [0,2.7,z+22], 18, (0,0)),
        ('section', [-1,.11,0], [0,10,z-1], 79, (0,0)),
        ('aqueduct', [-1,.32,-.29], [0,9,z-37], 62, None),
        ('imperial', [.44,.32,-1], [0,16,z+26], 30, None),
    ]):
        keep = [slice(None), mid[:,2]<z+35, (mid[:,1]<5.4)&(mid[:,0]<7)&(mid[:,2]<z+31),
                slice(None),mid[:,2]<z-12,mid[:,2]>z+17][i]
        im = view(tri[keep], rgb[keep], eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'naumachia-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'BYZANTINE   /   PORPHYRA    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'naumachia.png')


if __name__ == '__main__':
    main()
