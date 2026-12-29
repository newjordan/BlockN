"""OPENBLAS_NUM_THREADS=1 python -m scripts.gericht_plates [--reload]"""
from pathlib import Path
import sys
import numpy as np

from core.architecture import BuildRequest, build
from core.architecture.germancastles import EIFEL
from core.architecture.stone_routes import blocked
from core.architecture.gericht import route
from scripts.stone_instances import export_instances
from scripts.castle_plates import geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'gericht.glb'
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
    errors = list(blocked(tri[tri[:,:,0].max(1)>401],route()))
    assert not errors, errors
    print(path, len(boxes), 'members', len(tri), 'faces;',len(list(route())), 'clear samples')
    sheet = Image.new('RGB', (1800, 2520), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [.45,.49,1], [217,16,54], 555, None),
        ('interior', [-1,.12,.17], [460,20,73.5], 32, (0,451)),
        ('section', [0,0,-1], [439,17,73.5], 86, (2,73.5)),
        ('conch', [-1,.13,-.24], [465,21,73.5], 31, (0,464)),
        ('gaol', [.12,.1,-1], [452,6,80], 26, (2,76)),
        ('bridge', [.56,.44,-1], [439,18,74], 97, None),
        ('jury', [-1,.16,.22], [420,17,73.5], 17, (0,414)),
        ('descent', [-.28,.45,-1], [452,10,73.5], 35, (2,73.5)),
    ]):
        if i == 1:
            keep = tri[:,:,0].max(1)>401
            tri, rgb = tri[keep], rgb[keep]
        im = view(tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'gericht-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'BURG ELTZ   /   HOCHGERICHT    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'gericht.png')
    sheet.resize((700,980), Image.Resampling.LANCZOS).save(OUT / "gericht-preview.png")


if __name__ == '__main__':
    main()
