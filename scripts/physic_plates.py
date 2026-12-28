"""OPENBLAS_NUM_THREADS=1 python -m scripts.physic_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.cathedral import Cathedral
from core.architecture.infirmary import rounds, site
from core.architecture.physic import faults
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'physic.glb'
    expected = None
    request = BuildRequest(product='gothic-cathedral', detail='concept', variant='rayonnant', parameters={"physic":True})
    if '--reload' not in sys.argv:
        result = build(request)
        assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status == 'fail']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    assert rounds(Cathedral(request), boxes)
    errors = list(faults(Cathedral(request), boxes))
    assert not errors, errors
    X,Z = site(Cathedral(request))
    print(path, len(boxes), 'members', len(tri), 'faces; link, beds, physic circuit and sanctuary clear')
    sheet = Image.new('RGB', (1800, 1260), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [1,.64,.88], [15,18,6], 122, None),
        ('interior', [.025,.095,-1], [X,4,Z+26], 15, (2,Z+20.3)),
        ('section', [-1,.14,.04], [X,5,Z+18], 45, (0,X-.1)),
        ('garden', [1,.62,.38], [X+14,3,Z+12], 29, None),
    ]):
        if name == 'garden':
            keep = tri[:,:,0].min(axis=1)>X-7
            tri,rgb = tri[keep],rgb[keep]
        im = view(tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'physic-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'RAYONNANT   /   PHYSIC GARDEN    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'physic.png')


if __name__ == '__main__':
    main()
