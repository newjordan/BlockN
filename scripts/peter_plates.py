"""OPENBLAS_NUM_THREADS=1 python -m scripts.peter_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.cathedral import Cathedral
from core.architecture.abbey import clear_aisle, night_route
from core.architecture.abbey_tower import accessible, site
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'peter.glb'
    expected = None
    request = BuildRequest(product='gothic-cathedral', detail='concept', variant='rayonnant', parameters={'refectory':True,'dormitory':True,'foundry':True})
    if '--reload' not in sys.argv:
        result = build(request)
        assert result.quality.status == 'pass', [(c.code,c.observed,c.primitive_ids[:2]) for c in result.quality.checks if c.status == 'fail']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert abs(boxes[:,0,1].min())<1e-5

    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    assert clear_aisle(Cathedral(request), boxes)
    assert night_route(Cathedral(request), boxes)
    boxes[:,:,1] -= 2.52-Cathedral(request).b
    assert accessible(Cathedral(request), boxes)
    from core.architecture.foundry import faults
    errors = list(faults(Cathedral(request),boxes))
    assert not errors, errors
    X,Z = site(Cathedral(request))
    print(path, len(boxes), 'members', len(tri), 'faces; pit, gallery, aisles, stairs and sound stages clear')
    sheet = Image.new('RGB', (1800, 1890), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [1,.55,-.75], [18,16,-16], 147, None),
        ('interior', [.1,.08,-1], [X,6,Z-26], 26, (2,Z-32)),
        ('section', [-1,.08,.03], [X,15,Z-19], 59, (0,X-.4)),
        ('pit', [-.48,.85,-1], [X,.4,Z-26], 10, None),
        ('arcade', [1,.31,-.23], [X,8,Z-11], 34, None),
        ('stair', [-1,.22,-.18], [X,3,Z-21], 19, (0,X+1)),
    ]):
        if name != "exterior":
            center[1] += 2.52-Cathedral(request).b
        keep = slice(None)
        if name == 'pit':
            keep = (tri[:,:,1].min(1)<5) & (tri[:,:,2].mean(1)<Z-20)
        elif name == 'arcade':
            keep = tri[:,:,0].mean(1)>X-7
        im = view(tri[keep], rgb[keep], eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'peter-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'RAYONNANT   /   GREAT PETER    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'peter.png')


if __name__ == '__main__':
    main()
