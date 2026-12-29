"""OPENBLAS_NUM_THREADS=1 python -m scripts.boyahane_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.boyahane import faults, route, Z
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'boyahane.glb'
    expected = None
    request = BuildRequest(product="ottoman-mosque", variant="imperial", width=42, height=60, depth=72, bays=20, detail="concept", parameters={"boyahane":True})
    if '--reload' not in sys.argv:
        result = build(request)
        assert result.quality.status == 'pass', [(c.code,c.primitive_ids[:5]) for c in result.quality.checks if c.status == 'fail']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    assert not (errors := list(faults(boxes))), errors
    print(path, len(boxes), 'members', len(tri), 'faces;',len(list(route())),'clear samples')
    sheet = Image.new('RGB', (1800, 2520), '#282b31')
    lo, hi = tri[:,:,0].min(1), tri[:,:,0].max(1)
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [.49,.56,-1], [64,17,-14], 212, None),
        ('cascade', [1,.68,-.74], [66,12,Z], 94, None),
        ('interior', [-.46,.3,-1], [64,10,Z], 31, (2,Z-1)),
        ('section', [0,.08,-1], [64,14,Z], 90, (2,Z)),
        ('chain', [.4,.28,-1], [36,3,Z+4], 17, None),
        ('steam', [-.48,1,-.4], [92,24,Z], 39, None),
        ('rinse', [-1,.52,-.42], [135,8,Z], 45, None),
        ('viaduct', [.28,.36,-1], [133,6,Z], 72, None),
    ]):
        z = tri[:,:,2].mean(1)-Z
        y = tri[:,:,1].mean(1)
        keep = [slice(None),(lo>21)&(hi<104),(lo>52)&(hi<76),(lo>23)&(hi<104),
                (lo>29)&(hi<43)&(z>1)&(z<7)&(y<7), (lo>80)&(hi<104),
                lo>111,(lo>102.99)&(abs(z)<7.1)&((y<10.1)|(lo>150.99))][i]
        im = view(tri[keep], rgb[keep], eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'boyahane-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'IMPERIAL   /   BOYAHANE   /   SILK    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'boyahane.png')


if __name__ == '__main__':
    main()
