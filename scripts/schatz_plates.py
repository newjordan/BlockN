"""OPENBLAS_NUM_THREADS=1 python -m scripts.schatz_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.germancastles import EIFEL
from core.architecture.stone_routes import blocked
from core.architecture.schatz import route
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'schatz.glb'
    expected = None
    if '--reload' not in sys.argv:
        result = build(BuildRequest(product=EIFEL, seed=41, parameters={'roofline':'dormered-ridge'}))
        assert result.quality.status == 'pass', [(c.code,c.message,c.primitive_ids[:5]) for c in result.quality.checks if c.status != 'pass']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    errors = list(blocked(tri[tri[:,:,0].max(1)>131],route()))
    assert not errors, errors
    print(path, len(boxes), 'members', len(tri), 'faces;',len(list(route())), 'clear samples')
    sheet = Image.new('RGB', (1800, 1890), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [.55,.48,1], [50,14,46], 280, None),
        ('interior', [-1,.18,-.26], [166,23,73.5], 34, (0,161)),
        ('section', [0,0,-1], [155,23,73.5], 76, (2,73.5)),
        ('hoist', [.18,.09,-1], [166,23,73.5], 34, (2,72)),
        ('gallery', [-.18,.16,-1], [166,28,71], 27, (2,65)),
        ('bridge', [-.6,.36,-1], [154,20,74], 74, None),
    ]):
        if i == 1:
            keep = tri[:,:,0].max(1)>130
            tri, rgb = tri[keep], rgb[keep]
        im = view(tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'schatz-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'BURG ELTZ   /   SCHATZHAUS    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'schatz.png')


if __name__ == '__main__':
    main()
