"""OPENBLAS_NUM_THREADS=1 python -m scripts.muenzhaus_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.germancastles import EIFEL
from core.architecture.grammar import Bounds
from core.architecture.muenzhaus import faults
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'muenzhaus.glb'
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
    print(path, len(boxes), 'members', len(tri), 'faces; bullion bridge, press hall, stairs and assay galleries clear')
    sheet = Image.new('RGB', (1800, 1890), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [.88,.58,1], [-14,13,36], 181, None),
        ('interior', [-1,.17,-.32], [22,17,80.5], 21, (0,17)),
        ('section', [0,0,-1], [11,16,80.5], 64, (2,80.5)),
        ('press', [.17,.08,-1], [31,16.6,83], 13, (2,81)),
        ('stairs', [.06,.16,-1], [26,19,90.5], 29, (2,90.5)),
        ('ravine', [-.43,.34,-1], [11,16,80], 78, None),
    ]):
        im = view(tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'muenzhaus-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'BURG ELTZ   /   MÜNZHAUS    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'muenzhaus.png')


if __name__ == '__main__':
    main()
