"""OPENBLAS_NUM_THREADS=1 python -m scripts.pfennig_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.germancastles import EIFEL
from core.architecture.grammar import Bounds
from core.architecture.eltz_toll import faults
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'pfennig.glb'
    expected = None
    if '--reload' not in sys.argv:
        result = build(BuildRequest(product=EIFEL, seed=41, parameters={'roofline':'dormered-ridge'}))
        assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status == 'fail']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    bounds = [Bounds(*b) for b in boxes]
    errors = list(faults(bounds))
    assert not errors, errors
    print(path, len(boxes), 'members', len(tri), 'faces; 70 rises, toll street, treasury aisles and exchange clear')
    sheet = Image.new('RGB', (1800, 1260), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [-.7, .49, 1], [-5, 16, 13], 118, None),
        ('interior', [.16, .26, -1], [-21, 12, 46], 22, (2, 38.2)),
        ('section', [-1, 0, 0], [-30, 12, 45], 43, (0, -30)),
        ('strongroom', [.16, .19, -1], [-21, 3.2, 47], 17, (2, 41.1)),
    ]):
        im = view(tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'pfennig-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'BURG ELTZ   /   PFENNIG HOUSE    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'pfennig.png')


if __name__ == '__main__':
    main()
