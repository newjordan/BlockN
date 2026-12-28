"""OPENBLAS_NUM_THREADS=1 python -m scripts.weinhaus_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.germancastles import EIFEL
from core.architecture.grammar import Bounds
from core.architecture.weinhaus import faults
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'weinhaus.glb'
    expected = None
    if '--reload' not in sys.argv:
        result = build(BuildRequest(product=EIFEL, seed=41, parameters={'roofline':'dormered-ridge'}))
        assert result.quality.status == 'pass', [(c.code,c.message,c.primitive_ids[:5]) for c in result.quality.checks if c.status != 'pass']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    bounds = [Bounds(*b) for b in boxes]
    errors = list(faults(bounds))
    assert not errors, errors
    print(path, len(boxes), 'members', len(tri), 'faces; wine bridge, tasting arcade, stairs and cellars clear')
    sheet = Image.new('RGB', (1800, 1890), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [.69,.56,1], [5,13,40], 205, None),
        ('interior', [-1,.16,-.32], [71,18,80.5], 24, (0,63)),
        ('section', [0,0,-1], [60,14,80.5], 54, (2,80.5)),
        ('cellar', [-.29,.1,-1], [71,4.9,84], 20, (2,81.5)),
        ('stairs', [.07,.14,-1], [69,10,89.5], 24, (2,89.5)),
        ('ravine', [.47,.34,-1], [60,14,80], 72, None),
    ]):
        im = view(tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'weinhaus-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'BURG ELTZ   /   WEINHAUS    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'weinhaus.png')


if __name__ == '__main__':
    main()
