"""OPENBLAS_NUM_THREADS=1 python -m scripts.codex_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.cathedral import Cathedral
from core.architecture.codex import faults, site, routes
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'codex.glb'
    expected = None
    request = BuildRequest(product='gothic-cathedral', detail='concept', variant='rayonnant', parameters={"codex":True,"refectory":True,"dormitory":True,"great_chapter":True})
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
    errors = list(faults(c, tri))
    assert not errors, errors
    X,Z = site(Cathedral(request))
    print(path, len(boxes), 'members', len(tri), 'faces;', len(list(routes())), 'library samples clear')
    sheet = Image.new('RGB', (1800, 1890), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [1,.94,-.63], [X-55,13,Z-28], 238, None),
        ('library', [.56,.46,-1], [X,13,Z+20], 76, None),
        ('interior', [.05,.48,-1], [X,14,Z+28], 33, (2,Z+16)),
        ('section', [-1,.18,-.13], [X,12,Z+20], 68, (0,X)),
        ('exchange', [.14,.15,-1], [X,3,Z+11], 22, (2,Z+6)),
        ('archives', [-1,.25,-.15], [X+14,0,Z+20], 46, (0,X+13.5)),
    ]):
        keep = slice(None)
        if name != 'exterior':
            keep = tri[:,:,0].mean(1)>X-17
            if name == 'exchange':
                keep &= tri[:,:,1].mean(1)<c.b+8
            if name == 'interior':
                keep &= tri[:,:,1].mean(1)<c.b+20
        im = view(tri[keep], rgb[keep], eye, [center[0],center[1]+c.b,center[2]], span, (1800, 1200), cut)
        im.save(OUT / f'codex-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'RAYONNANT   /   CODEX    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'codex.png')


if __name__ == '__main__':
    main()
