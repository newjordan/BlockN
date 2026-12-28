"""OPENBLAS_NUM_THREADS=1 python -m scripts.raphael_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.cathedral import Cathedral
from core.architecture.raphael import faults, site
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'raphael.glb'
    expected = None
    request = BuildRequest(product='gothic-cathedral', detail='concept', variant='rayonnant', parameters={"raphael":True,"refectory":True,"dormitory":True,"great_chapter":True})
    if '--reload' not in sys.argv:
        result = build(request)
        assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status == 'fail']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    c = Cathedral(request)
    errors = list(faults(c, boxes))
    assert not errors, errors
    X,Z = site(Cathedral(request))
    print(path, len(boxes), 'members', len(tri), 'faces; wards, altar, stairs and galleries clear')
    sheet = Image.new('RGB', (1800, 1890), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [1,.78,1], [19,10,12], 170, None),
        ('lantern', [-.55,.52,-1], [X,8,Z], 67, None),
        ('interior', [-1,.13,.1], [X+5,6,Z], 18, (0,X-3)),
        ('section', [.08,.08,-1], [X,9,Z], 62, (2,Z-.3)),
        ('gallery', [.28,.35,-1], [X+13,5,Z-5], 26, (2,Z-7.4)),
        ('beds', [-.3,.58,-1], [X+14,2,Z+2], 17, (2,Z-1)),
    ]):
        keep = slice(None)
        if name != 'exterior':
            keep = tri[:,:,2].mean(1)>Z-21
            if name == 'beds':
                keep &= tri[:,:,1].mean(1)<6
        im = view(tri[keep], rgb[keep], eye, [center[0],center[1]+c.b,center[2]], span, (1800, 1200), cut)
        im.save(OUT / f'raphael-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'RAYONNANT   /   RAPHAEL    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'raphael.png')


if __name__ == '__main__':
    main()
