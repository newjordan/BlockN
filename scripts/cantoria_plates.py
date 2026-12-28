"""OPENBLAS_NUM_THREADS=1 python -m scripts.cantoria_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.cantoria import faults
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'cantoria.glb'
    request = BuildRequest(product='gothic-cathedral', detail='concept', parameters={'cantoria':True})
    expected = None
    if '--reload' not in sys.argv:
        result = build(request)
        assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status != 'pass']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    errors = list(faults(boxes))
    assert not errors, errors[:8]+errors[-4:]
    print(path, len(boxes), 'members', len(tri), 'faces; processions, 76 rises, choir ranks and rose eye clear')
    sheet = Image.new('RGB', (1800, 1890), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [.66,.42,-1], [0,22,-5], 119, None),
        ('screen', [-.34,.16,-1], [0,13,-47], 50, None),
        ('interior', [.18,-.09,-1], [0,3.7,-42], 24, (2,-48)),
        ('section', [0,0,-1], [0,5,-41], 27, (2,-41)),
        ('choir', [.55,.65,1], [0,10,-43], 55, None),
        ('rose', [0,0,-1], [0,17.5,-49], 16, None),
    ]):
        keep = slice(None) if i==0 else tri[:,:,2].mean(1)<(-47 if name=='rose' else -30)
        im = view(tri[keep], rgb[keep], eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'cantoria-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'GOTHIC CATHEDRAL   /   CANTORIA    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'cantoria.png')


if __name__ == '__main__':
    main()
