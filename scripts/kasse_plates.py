"""OPENBLAS_NUM_THREADS=1 python -m scripts.kasse_plates [--reload]"""
from pathlib import Path
import sys
import numpy as np

from core.architecture import BuildRequest
from core.architecture.germancastles import EIFEL, build_document, rule_checks, FORMS
from core.architecture.masonry import ashlar_checks
from core.architecture.stone_routes import blocked
from core.architecture.kasse import route
from scripts.stone_instances import export_instances
from scripts.castle_plates import geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'kasse.glb'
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
    errors = list(blocked(tri[(tri[:,:,0].max(1)>464)&(tri[:,:,2].max(1)>100)],route()))
    assert not errors, errors
    print(path, len(boxes), 'members', len(tri), 'faces;',len(list(route())), 'clear samples')
    sheet = Image.new('RGB', (1800, 2520), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [.35,.66,1], [267,18,72], 700, None),
        ('interior', [-.8,.5,-1], [572,25,145], 31, (0,571)),
        ('section', [0,.03,-1], [536,26,131], 140, (2,130.5)),
        ('houses', [.54,.55,1], [537,25,131], 160, None),
        ('chain', [.24,.38,-1], [518,27,131], 26, None),
        ('turn', [-1,.28,.32], [590,14,131], 36, (0,589)),
        ('tables', [.24,1.6,1], [536,22,119], 28, None),
        ('strongroom', [.32,.54,-1], [590,4,131], 23, (2,129)),
    ]):
        if i == 1:
            keep = (tri[:,:,0].max(1)>464)&(tri[:,:,2].max(1)>100)
            tri, rgb = tri[keep], rgb[keep]
        t,r = tri,rgb
        if i in (1,4,5,6,7):
            x,y,z = tri.mean(1).T
            keep = {1:(x<580)&(z>130)&(y<35),4:(x>507)&(x<529),5:x>580,
                    6:(x>528)&(x<544)&(y<30)&(z<132)&(y>17),7:(x>580)&(y<8)}[i]
            t,r = tri[keep],rgb[keep]
        im = view(t, r, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'kasse-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'BURG ELTZ   /   DREIKASSE    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'kasse.png')
    sheet.resize((700,980), Image.Resampling.LANCZOS).save(OUT / "kasse-preview.png")


if __name__ == '__main__':
    main()
