"""OPENBLAS_NUM_THREADS=1 python -m scripts.thalermill_plates [--reload]"""
from pathlib import Path
import sys
import numpy as np

from core.architecture import BuildRequest, build
from core.architecture.germancastles import EIFEL
from core.architecture.stone_routes import blocked
from core.architecture.thalermill import route
from scripts.stone_instances import export_instances
from scripts.castle_plates import geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'thalermill.glb'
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
    errors = list(blocked(tri[tri[:,:,0].max(1)>236],route()))
    assert not errors, errors
    print(path, len(boxes), 'members', len(tri), 'faces;',len(list(route())), 'clear samples')
    sheet = Image.new('RGB', (1800, 2520), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [.5,.49,1], [144,14,54], 418, None),
        ('interior', [-1,.22,-.25], [278,18,73.5], 34, (0,268)),
        ('section', [0,0,-1], [283,18,73.5], 94, (2,73.5)),
        ('hearths', [.64,.52,-1], [308,10,73.5], 59, None),
        ('press', [.13,.12,-1], [278,16,77.5], 13, (2,75)),
        ('bridge', [-.58,.42,-1], [269,17,74], 78, None),
        ('kiln', [.14,.14,-1], [298,16.5,80.5], 27, (2,77)),
        ('descent', [1,.55,.32], [307,13,73.5], 62, None),
    ]):
        if i == 1:
            keep = tri[:,:,0].max(1)>236
            tri, rgb = tri[keep], rgb[keep]
        im = view(tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'thalermill-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'BURG ELTZ   /   THALERMUEHLE    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'thalermill.png')
    sheet.resize((700,980), Image.Resampling.LANCZOS).save(OUT / "thalermill-preview.png")


if __name__ == '__main__':
    main()
