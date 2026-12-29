"""OPENBLAS_NUM_THREADS=1 python -m scripts.logen_plates [--reload]"""
from pathlib import Path
import sys
import numpy as np

from core.architecture import BuildRequest
from core.architecture.germancastles import BAVARIA, build_document, rule_checks, FORMS
from core.architecture.masonry import ashlar_checks
from core.architecture.logen import faults, Bounds
from core.architecture.logen import routes
from scripts.stone_instances import export_instances
from scripts.castle_plates import geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'logen.glb'
    expected = None
    if '--reload' not in sys.argv:
        doc = build_document(BuildRequest(product=BAVARIA, seed=41, parameters={'roofline':'dormered-ridge'}))
        for code,ok,*_ in rule_checks(doc,FORMS[BAVARIA]):
            assert ok, code
        for check in ashlar_checks(doc):
            assert check.status == 'pass', (check.code,check.primitive_ids[:5])
        expected = len(doc.placements)
        export_instances(doc, path)
        print(expected, 'members exported', flush=True)
        del doc
    counts = []
    tri, rgb, boxes = geometry(path, face_counts=counts)
    # Shared GLB instances store linear PBR factors; convert shaded values for the PNG.
    rgb = 255 * np.clip(rgb / 255, 0, 1) ** (1 / 2.2)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    bad = list(faults(Bounds(lo,hi) for lo,hi in boxes))
    assert not bad, bad[:5]
    print(path, len(boxes), 'members', len(tri), 'faces;',len(list(routes())), 'clear envelopes',flush=True)
    sheet = Image.new('RGB', (1800, 2520), '#282b31')
    x,y,z = np.repeat(boxes.mean(axis=1),counts,axis=0).T
    hall = (z<-30)&(z>-78)&(x>-33.2)&(x<13.1)
    east = hall&(x>-5.1)&(z>-58)
    for i, (name, eye, center, span, cut, keep) in enumerate([
        ('exterior', [-1,.65,-.5], [-12,30,105], 560, None, slice(None)),
        ('palace', [1,.46,.65], [-10,29,-51], 136, None,hall),
        ('interior', [-1,.14,.42], [-7,43,-45], 30, None,hall&(x>-11)&(z>-57)&(y>33)),
        ('section', [0,.08,1], [-10,28,-44], 98, (2,-44),hall&(z>-58)),
        ('stair', [.32,.68,1], [4,38,-44], 44, None,east&(y>33)&(y<44)&(z<-31)),
        ('box', [-1,.32,.45], [-7,44,-41], 10, None,hall&(x>-9.3)&(z<-38)&(z>-44)&(y>41)),
        ('barrel', [.28,.18,1], [4,46,-44], 31, None,east&(y>39)&(z<-34)),
        ('stage', [.34,.58,1], [-18,41,-55], 65, None,hall&(x<-5)&(y>33)&(y<48)&(z<-34)),
    ]):
        t, colors = tri[keep],rgb[keep]
        im = view(t, colors, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'logen-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'PALAS   /   KOENIGSLOGEN    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'logen.png')
    sheet.resize((630,882),Image.Resampling.LANCZOS).save(OUT / 'logen-preview.png')


if __name__ == '__main__':
    main()
