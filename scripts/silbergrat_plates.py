"""OPENBLAS_NUM_THREADS=1 python -m scripts.silbergrat_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.germancastles import EIFEL
from core.architecture.grammar import Bounds
from core.architecture.eltz_mint import faults
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'silbergrat.glb'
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
    print(path, len(boxes), 'members', len(tri), 'faces; exchange, stair, striking halls, furnace mouths and both flues clear')
    sheet = Image.new('RGB', (1800, 1890), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [-1,.52,1], [1,14,33], 162, None),
        ('interior', [.14,.26,-1], [-21,17,76], 26, (2,72)),
        ('section', [-1,0,0], [-25.75,16,81], 50, (0,-25.75)),
        ('bridge', [-1,.35,.22], [-21,10,61], 43, None),
        ('assay', [-1,.14,-.12], [-25.75,18,89], 21, (0,-25.75)),
        ('cliff', [.73,.35,1], [-21,15,81], 54, None),
    ]):
        im = view(tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'silbergrat-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'BURG ELTZ   /   SILBERGRAT    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'silbergrat.png')


if __name__ == '__main__':
    main()
