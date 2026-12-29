"""OPENBLAS_NUM_THREADS=1 python -m scripts.eidburg_plates [--reload]"""
from pathlib import Path
import sys
import numpy as np

from core.architecture import BuildRequest, build
from core.architecture.germancastles import EIFEL
from core.architecture.stone_routes import blocked
from core.architecture.eidburg import route
from scripts.stone_instances import export_instances
from scripts.castle_plates import geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'eidburg.glb'
    expected = None
    if '--reload' not in sys.argv:
        result = build(BuildRequest(product=EIFEL, seed=41, parameters={'roofline':'dormered-ridge'}))
        assert result.quality.status == 'pass', [(c.code,c.message,c.primitive_ids[:5]) for c in result.quality.checks if c.status != 'pass']
        expected = len(result.document.placements)
        export_instances(result.document, path)
        print(expected, "members exported", flush=True)
        del result
    tri, rgb, boxes = geometry(path)
    # Shared GLB instances store linear PBR factors; convert shaded values for the PNG.
    rgb = 255 * np.clip(rgb / 255, 0, 1) ** (1 / 2.2)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    errors = list(blocked(tri[tri[:,:,0].max(1)>325],route()))
    assert not errors, errors
    print(path, len(boxes), 'members', len(tri), 'faces;',len(list(route())), 'clear samples')
    sheet = Image.new('RGB', (1800, 2520), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [.45,.49,1], [182,16,54], 490, None),
        ('interior', [-1,.14,.24], [358,18,73.5], 25, (0,346)),
        ('section', [0,0,-1], [366,23,73.5], 101, (2,73.5)),
        ('spiral', [-1,.27,.06], [392,23,73.5], 39, (0,387)),
        ('lift', [.12,.16,-1], [392,30,73.5], 37, (2,72)),
        ('bridge', [-.48,.38,-1], [366,22,74], 99, None),
        ('seals', [.13,.26,-1], [392,22,82], 23, (2,81)),
        ('ascent', [-.86,.52,1], [343,13,73.5], 53, None),
    ]):
        if i == 1:
            keep = tri[:,:,0].max(1)>325
            tri, rgb = tri[keep], rgb[keep]
        im = view(tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'eidburg-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'BURG ELTZ   /   EIDBURG    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'eidburg.png')
    sheet.resize((700,980), Image.Resampling.LANCZOS).save(OUT / "eidburg-preview.png")


if __name__ == '__main__':
    main()
