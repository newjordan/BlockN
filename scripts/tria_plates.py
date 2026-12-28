"""OPENBLAS_NUM_THREADS=1 python -m scripts.tria_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.byzantine import Church, choir_clear
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'tria.glb'
    expected = None
    request = BuildRequest(product='byzantine-church', variant='five-dome', detail='concept',
                           width=26, height=35, depth=40, bays=16, parameters={"triconch": True, 'harbour': True, 'castellum': True})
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
    from core.architecture.harbour import faults
    assert not list(faults(c, boxes))
    from core.architecture.tria import calibrated, centre, faults as tank_faults
    assert not list(tank_faults(c, boxes)) and calibrated(c, boxes)
    print(path, len(boxes), 'members', len(tri), 'faces; inlet, 1/1.5/2 m outlets, 44 rises and inspection walks clear')
    z = centre(c)
    sheet = Image.new('RGB', (1800, 1890), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [-1,.55,.62], [-14,13,z+5], 137, None),
        ('quay', [-.48,.31,1], [-32,17,z+6], 67, None),
        ('interior', [-.9,.27,.18], [-38,16,z], 34, (0,-38.1)),
        ('section', [-1,0,0], [-38,18,z-14], 70, (0,-38)),
        ('gauges', [.08,.34,-1], [-38,14,z+8], 18, (2,z+4)),
        ('arcade', [.27,.3,1], [-30,10,z+14], 43, None),
    ]):
        keep = slice(None) if i==0 else (tri[:,:,0].mean(1)<-11) & (tri[:,:,2].mean(1)<z+17)
        im = view(tri[keep], rgb[keep], eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'tria-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'BYZANTINE   /   TRIA    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'tria.png')


if __name__ == '__main__':
    main()
