"""OPENBLAS_NUM_THREADS=1 python -m scripts.horologium_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.cathedral import Cathedral
from core.architecture.horologium import faults, site
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'horologium.glb'
    expected = None
    request = BuildRequest(product='gothic-cathedral', detail='concept', variant='rayonnant', parameters={"horologium":True,"refectory":True,"dormitory":True,"great_chapter":True})
    if '--reload' not in sys.argv:
        result = build(request)
        assert result.quality.status == 'pass', [(c.code,str(c)[:500]) for c in result.quality.checks if c.status == 'fail']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    c = Cathedral(request)
    boxes[:,:,1] -= 7.4-c.b
    tri[:,:,1] -= 7.4-c.b
    errors = list(faults(c, boxes))
    assert not errors, errors
    X,Z = site(Cathedral(request))
    print(path, len(boxes), 'members', len(tri), 'faces; cross passage, stairs and keeper bridge clear')
    sheet = Image.new('RGB', (1800, 1890), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [1,.94,-.63], [X-32,13,Z-38], 206, None),
        ('transept', [.47,.32,-1], [X,10,Z-4], 51, None),
        ('interior', [.09,.07,-1], [X,12,Z+1], 36, (2,Z-3)),
        ('section', [-1,.14,-.17], [X,9,Z-5], 53, (0,X+3.7)),
        ('zodiac', [0,0,-1], [X,14,Z+2], 19, (2,Z+1)),
        ('wells', [.34,.16,1], [X,5,Z+4], 39, None),
    ]):
        keep = slice(None)
        if name != 'exterior':
            keep = tri[:,:,0].mean(1)>X-14
            if name == 'wells':
                keep &= tri[:,:,2].mean(1)<Z+4.9
        im = view(tri[keep], rgb[keep], eye, [center[0],center[1]+c.b,center[2]], span, (1800, 1200), cut)
        im.save(OUT / f'horologium-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'RAYONNANT   /   HOROLOGIUM    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'horologium.png')


if __name__ == '__main__':
    main()
