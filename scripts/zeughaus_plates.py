"""OPENBLAS_NUM_THREADS=1 python -m scripts.zeughaus_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.germancastles import EIFEL
from core.architecture.stone_routes import blocked
from core.architecture.zeughaus import route
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'zeughaus.glb'
    expected = None
    if '--reload' not in sys.argv:
        result = build(BuildRequest(product=EIFEL, seed=41, parameters={'roofline':'dormered-ridge'}))
        assert result.quality.status == 'pass', [(c.code,c.message,c.primitive_ids[:5]) for c in result.quality.checks if c.status != 'pass']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    errors = list(blocked(tri[tri[:,:,0].max(1)>174],route()))
    assert not errors, errors
    print(path, len(boxes), 'members', len(tri), 'faces;',len(list(route())), 'clear samples')
    sheet = Image.new('RGB', (1800, 2520), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [.42,.49,1], [87,14,46], 352, None),
        ('interior', [-1,.19,-.27], [226,17,73.5], 40, (0,212)),
        ('section', [0,0,-1], [211,17,73.5], 75, (2,73.5)),
        ('wheel', [.32,.17,-1], [226,20,73.5], 18, (2,70)),
        ('mail', [-.22,.1,-1], [222,17,79.5], 14, (2,77)),
        ('bridge', [-.58,.42,-1], [211,18,74], 86, None),
        ('range', [-1,.06,.09], [238,7.5,73.5], 14, (0,230)),
        ('descent', [.26,.24,-1], [226,10,82.5], 29, (2,81.65)),
    ]):
        if i == 1:
            keep = tri[:,:,0].max(1)>176
            tri, rgb = tri[keep], rgb[keep]
        im = view(tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'zeughaus-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'BURG ELTZ   /   ZEUGHAUS    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'zeughaus.png')


if __name__ == '__main__':
    main()
