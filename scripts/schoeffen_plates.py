"""OPENBLAS_NUM_THREADS=1 python -m scripts.schoeffen_plates [--reload]"""
from pathlib import Path
import sys
import numpy as np

from core.architecture import BuildRequest
from core.architecture.germancastles import EIFEL, build_document, rule_checks, FORMS
from core.architecture.masonry import ashlar_checks
from core.architecture.stone_routes import blocked
from core.architecture.schoeffen import route
from scripts.stone_instances import export_instances
from scripts.castle_plates import geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'schoeffen.glb'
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
    faces = len(tri)
    keep = tri[:,:,0].max(1)>579
    tri,rgb = tri[keep],rgb[keep]
    errors = list(blocked(tri[(tri[:,:,0].max(1)>596)&(tri[:,:,2].max(1)>98)],route()))
    assert not errors, errors
    print(path, len(boxes), 'members', faces, 'faces;',len(list(route())), 'clear samples')
    sheet = Image.new('RGB', (1800, 2520), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [.58,.64,1], [619,28,131], 134, None),
        ('interior', [-1,.36,.35], [657,32,130], 34, (0,652.1)),
        ('section', [0,.06,-1], [635,31,131], 108, (2,130.4)),
        ('ring', [.25,2,1], [634,24,130], 50, None),
        ('cells', [.34,1,1], [634,18,130], 48, None),
        ('descent', [.31,.68,1], [609,20,132], 25, None),
        ('judges', [-.62,.86,1], [658,24,130], 16, None),
        ('bars', [1,.28,.45], [626,19,125], 13, None),
    ]):
        t,r = tri,rgb
        x,y,z = tri.mean(1).T
        keep = {0:x>579,1:(x>650)&(z<137)&(z>124),2:x>599.99,
                3:(y<27)&(x>618),4:(y<22.8)&(x>618),5:(x>600)&(x<618),
                6:(x>651)&(y<26)&(z<135)&(z>126),7:(x<633)&(y<22.8)&(z<130)&(z>119)}[i]
        t,r = tri[keep],rgb[keep]
        im = view(t, r, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'schoeffen-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'BURG ELTZ   /   SCHOEFFENRING    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'schoeffen.png')
    sheet.resize((700,980), Image.Resampling.LANCZOS).save(OUT / "schoeffen-preview.png")


if __name__ == '__main__':
    main()
