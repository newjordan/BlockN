"""OPENBLAS_NUM_THREADS=1 python -m scripts.wollhof_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.germancastles import EIFEL
from core.architecture.grammar import Bounds
from core.architecture.wollhof import faults
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'wollhof.glb'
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
    print(path, len(boxes), 'members', len(tri), 'faces; pack road, twelve docks, cloth halls, twin stairs and counting house clear')
    sheet = Image.new('RGB', (1800, 1890), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [-1,.56,1], [-13,14,33], 173, None),
        ('interior', [-1,.15,.26], [-49,4,34], 25, (0,-54)),
        ('section', [0,0,-1], [-53,10,39], 50, (2,39)),
        ('merchant', [.21,.18,-1], [-67,14,31], 23, (2,26)),
        ('stairs', [-1,.14,.12], [-71,7,32], 31, (0,-71)),
        ('market', [-.64,.38,1], [-54,12,35], 67, None),
    ]):
        im = view(tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'wollhof-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'BURG ELTZ   /   WOLLHOF    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'wollhof.png')


if __name__ == '__main__':
    main()
