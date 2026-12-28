"""OPENBLAS_NUM_THREADS=1 python -m scripts.fleece_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.cathedral import Cathedral
from core.architecture.abbey import clear_aisle, night_route
from core.architecture.abbey_tower import accessible
from core.architecture.wool_exchange import faults, site
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'fleece.glb'
    expected = None
    request = BuildRequest(product='gothic-cathedral', detail='concept', variant='rayonnant', parameters={'refectory':True,'dormitory':True,'campanile':True,'wool_exchange':True})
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
    assert accessible(Cathedral(request), boxes)
    errors = list(faults(Cathedral(request),boxes))
    assert not errors, errors
    X,Z = site(Cathedral(request))
    print(path, len(boxes), 'members', len(tri), 'faces; market, guild, stairs, dorter and sound stages clear')
    sheet = Image.new('RGB', (1800, 1890), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [1,.55,-.75], [18,16,-18], 160, None),
        ('stairs', [.62,.38,-1], [X,8,Z-7], 50, None),
        ('interior', [.15,.10,-1], [X,11.6,Z], 22, (2,Z-8)),
        ('section', [-1,.06,.02], [X,8,Z-6], 49, (0,X-3)),
        ('market', [.16,.06,-1], [X,3.8,Z], 20, (2,Z-7)),
        ('crossing', [-.52,.22,-1], [X,5,Z-14], 26, (2,Z-19)),
    ]):
        keep = slice(None)
        if name != 'exterior':
            keep = (tri[:,:,0].mean(1)>X-10) & (tri[:,:,2].mean(1)<Z+14)
        im = view(tri[keep], rgb[keep], eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'fleece-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'RAYONNANT   /   GOLDEN FLEECE    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'fleece.png')


if __name__ == '__main__':
    main()
