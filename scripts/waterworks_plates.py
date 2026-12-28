"""OPENBLAS_NUM_THREADS=1 python -m scripts.waterworks_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.cathedral import Cathedral
from core.architecture.abbey import night_route
from core.architecture.waterworks import faults, site
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'waterworks.glb'
    expected = None
    request = BuildRequest(product='gothic-cathedral', detail='concept', variant='rayonnant', parameters={"waterworks":True})
    if '--reload' not in sys.argv:
        result = build(request)
        assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status == 'fail']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    assert night_route(Cathedral(request), boxes)
    errors = list(faults(Cathedral(request), boxes))
    assert not errors, errors
    X,Z = site(Cathedral(request))
    print(path, len(boxes), 'members', len(tri), 'faces; night stair, bridge, eight drops, tailrace and lavabo circuit clear')
    sheet = Image.new('RGB', (1800, 1260), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [1,.64,-1], [12,17,-9], 125, None),
        ('interior', [-1,.12,.05], [X,7.5,Z], 12, (0,X-5)),
        ('section', [.06,.09,-1], [X,5,Z], 32, (2,Z-1)),
        ('lavabo', [.4,1,-.4], [X-9.6,1,Z+32.5], 13, None),
    ]):
        if name == 'lavabo':
            keep = (tri[:,:,1].min(axis=1)<5) & (tri[:,:,2].min(axis=1)>Z+24)
            tri,rgb = tri[keep],rgb[keep]
        keep = tri[:,:,2].min(axis=1) < Z-.6 if name == "section" else slice(None)
        im = view(tri[keep], rgb[keep], eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'waterworks-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'RAYONNANT   /   GREAT DRAIN    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'waterworks.png')


if __name__ == '__main__':
    main()
