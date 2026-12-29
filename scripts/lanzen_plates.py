"""OPENBLAS_NUM_THREADS=1 python -m scripts.lanzen_plates [--reload]"""
from pathlib import Path
import sys
import numpy as np

from core.architecture import BuildRequest
from core.architecture.germancastles import EIFEL, build_document, rule_checks, FORMS
from core.architecture.masonry import ashlar_checks
from core.architecture.stone_routes import blocked
from core.architecture.lanzen import route
from scripts.stone_instances import export_instances
from scripts.castle_plates import geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'lanzen.glb'
    expected = None
    if '--reload' not in sys.argv:
        doc = build_document(BuildRequest(product=EIFEL, seed=41, parameters={'roofline':'dormered-ridge'}))
        for code,ok,*_ in rule_checks(doc,FORMS[EIFEL]):
            assert ok, code
        for check in ashlar_checks(doc):
            assert check.status == 'pass', (check.code,check.primitive_ids[:5])
        expected = len(doc.placements)
        export_instances(doc, path)
        print(expected, 'members exported', flush=True)
        del doc
    tri, rgb, boxes = geometry(path)
    # Shared GLB instances store linear PBR factors; convert shaded values for the PNG.
    rgb = 255 * np.clip(rgb / 255, 0, 1) ** (1 / 2.2)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    errors = list(blocked(tri[(tri[:,:,0].max(1)>450)&(tri[:,:,2].max(1)>78)],route()))
    assert not errors, errors
    print(path, len(boxes), 'members', len(tri), 'faces;',len(list(route())), 'clear samples')
    sheet = Image.new('RGB', (1800, 2520), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [.45,.49,1], [217,16,54], 555, None),
        ('interior', [.27,.25,-1], [462,13,132], 20, (2,130.5)),
        ('section', [-1,0,0], [462,26,111], 86, (0,462)),
        ('shields', [.22,.24,-1], [462,10,96], 16, (2,92)),
        ('gate', [1,.33,.24], [462,11,114], 35, None),
        ('spire', [.75,.48,1], [462,22,117], 84, None),
        ('rack', [.15,.84,-1], [462,11,131], 16, (2,130)),
        ('descent', [-1,.16,.24], [462,10,97], 33, (0,462)),
    ]):
        if i == 1:
            keep = (tri[:,:,0].max(1)>450)&(tri[:,:,2].max(1)>78)
            tri, rgb = tri[keep], rgb[keep]
        im = view(tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'lanzen-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'BURG ELTZ   /   LANZENSTEIN    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'lanzen.png')
    sheet.resize((700,980), Image.Resampling.LANCZOS).save(OUT / "lanzen-preview.png")


if __name__ == '__main__':
    main()
