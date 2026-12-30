"""OPENBLAS_NUM_THREADS=1 python -m scripts.herdburg_plates [--reload]"""
from pathlib import Path
import sys
import numpy as np

from core.architecture import BuildRequest
from core.architecture.germancastles import EIFEL, build_document, rule_checks, FORMS
from core.architecture.masonry import ashlar_checks
from core.architecture.stone_routes import blocked
from core.architecture.herdburg import route
from scripts.stone_instances import export_instances
from scripts.castle_plates import geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'herdburg.glb'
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
    keep = tri[:,:,0].max(1)>628
    tri,rgb = tri[keep],rgb[keep]
    errors = list(blocked(tri[(tri[:,:,0].max(1)>644)&(tri[:,:,2].max(1)>98)],route()))
    assert not errors, errors
    print(path, len(boxes), 'members', faces, 'faces;',len(list(route())), 'clear samples')
    sheet = Image.new('RGB', (1800, 2520), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [1,.53,-1.4], [678,29,144], 116, None),
        ('interior', [.18,.25,-1], [694,36,144], 43, (2,137)),
        ('section', [-1,.04,.03], [682,30,145], 101, (0,682)),
        ('hearth', [.3,.38,-1], [694,27,148], 18, (2,141)),
        ('smoke', [.65,.52,1], [695,44,153], 63, None),
        ('lift', [-1,.34,-.45], [708,32,139.5], 31, (0,706.1)),
        ('stair', [.34,1.8,1], [663,26,141], 38, None),
        ('sheaves', [.25,.32,-1], [708,39,139.5], 9, None),
    ]):
        x,y,z = tri.mean(1).T
        keep = {0:x>628,1:(x>676)&(y<43),2:x<712,
                3:(x>688)&(x<700)&(y<31.8),4:(x>675)&(z>149.6)&(tri[:,:,2].min(1)>149.49),
                5:(tri[:,:,2].min(1)>136.6)&(x<711)&(z<142)&(y<43),6:(z>136.49)&(tri[:,:,0].min(1)>=650)&(tri[:,:,0].max(1)<=676)&(y>18),
                7:(x>705)&(tri[:,:,2].min(1)>137)&(z<142)&(y<42)&(y>34)}[i]
        t,r = tri[keep],rgb[keep]
        im = view(t, r, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'herdburg-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'BURG ELTZ   /   HERDBURG    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'herdburg.png')
    sheet.resize((700,980), Image.Resampling.LANCZOS).save(OUT / "herdburg-preview.png")


if __name__ == '__main__':
    main()
