"""OPENBLAS_NUM_THREADS=1 python -m scripts.tuzla_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.tuzla import faults, route, Z
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'tuzla.glb'
    expected = None
    request = BuildRequest(product="ottoman-mosque", variant="imperial", width=42, height=60, depth=72, bays=20, detail="concept", parameters={"tuzla":True})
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
        ('exterior', [.6,.77,1], [43,21,-13], 192, None),
        ('pans', [.45,1,-.8], [73,5,Z], 82, None),
        ('interior', [.45,.34,-1], [33,9,Z], 40, (2,Z)),
        ('section', [0,.07,-1], [65,9,Z], 95, (2,Z)),
        ('balance', [.45,.42,-1], [37.6,2.7,Z+4.6], 9, None),
        ('lock', [-1,.65,.44], [33,4,Z+40], 55, None),
        ('portcullis', [.34,.33,1], [33,5,Z+59], 25, None),
        ('aqueduct', [1,.42,-.4], [105,4,Z-22], 74, None),
    ]):
        z = tri[:,:,2].mean(1)-Z
        y = tri[:,:,1].mean(1)
        keep = [slice(None),(lo>=44)&(hi<=104),(lo>21)&(hi<44.1)&(z<11),(lo>21)&(z<11),
                (lo>34.5)&(hi<40.7)&(z>3.45)&(z<5.75)&(y<6), (lo>24)&(z>15),
                (lo>24)&(z>49),lo>=104][i]
        im = view(tri[keep], rgb[keep], eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'tuzla-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'IMPERIAL   /   TUZLA   /   SALT    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'tuzla.png')
    sheet.resize((700,980), Image.Resampling.LANCZOS).save(OUT / "tuzla-preview.png")


if __name__ == '__main__':
    main()
