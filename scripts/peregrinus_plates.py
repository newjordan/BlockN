"""OPENBLAS_NUM_THREADS=1 python -m scripts.peregrinus_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.cathedral import Cathedral
from core.architecture.peregrinus import faults, site, routes
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'peregrinus.glb'
    expected = None
    request = BuildRequest(product='gothic-cathedral', detail='concept', variant='rayonnant', parameters={"peregrinus":True,"refectory":True,"dormitory":True,"great_chapter":True})
    if '--reload' not in sys.argv:
        result = build(request)
        assert result.quality.status == 'pass', [str(c)[:500] for c in result.quality.checks if c.status == 'fail']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    c = Cathedral(request)
    c.b = 2.52
    errors = list(faults(c, tri))
    assert not errors, errors
    X,Z = site(Cathedral(request))
    print(path, len(boxes), 'members', len(tri), 'faces;', len(list(routes())), 'route samples clear')
    sheet = Image.new('RGB', (1800, 2520), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [1,.83,-.52], [X-15,14,Z+10], 294, None),
        ('wards', [-1,.56,-.62], [X,10,Z-80], 82, None),
        ('interior', [.18,.14,-1], [X,4,Z-85], 19, (2,Z-94)),
        ('section', [-1,.06,-.08], [X,10,Z-81], 65, (0,X-2)),
        ('oratory', [-1,.24,-.54], [X-9,14,Z-81], 23, None),
        ('ramp', [1,.35,-.6], [X+6,7,Z-53], 60, None),
        ('dormitory', [.13,.94,-.5], [X,10,Z-81], 28, None),
        ('street', [-.3,.52,-1], [X+8,9,Z-75], 17, (2,Z-80)),
    ]):
        keep = slice(None)
        if name != 'exterior':
            keep = tri[:,:,2].mean(1)<Z
            if name == 'dormitory':
                keep &= (tri[:,:,1].mean(1)<12)&(abs(tri[:,:,2].mean(1)-Z+81)<9)
            if name == 'oratory':
                keep &= abs(tri[:,:,2].mean(1)-Z+81)<9
            if name == 'street':
                keep &= tri[:,:,0].mean(1)>X+5
        im = view(tri[keep], rgb[keep], eye, [center[0],center[1],center[2]], span, (1800, 1200), cut)
        im.save(OUT / f'peregrinus-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'RAYONNANT   /   PEREGRINUS    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'peregrinus.png')


if __name__ == '__main__':
    main()
