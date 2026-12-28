"""OPENBLAS_NUM_THREADS=1 python -m scripts.kundry_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.germancastles import BAVARIA
from core.architecture.kundry import clear, Bounds
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'kundry.glb'
    expected = None
    if '--reload' not in sys.argv:
        result = build(BuildRequest(product=BAVARIA, seed=41, parameters={'roofline':'dormered-ridge'}))
        assert result.quality.status == 'pass', [(c.code,c.primitive_ids[:5]) for c in result.quality.checks if c.status == 'fail']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    check = [Bounds(lo,hi) for lo,hi in boxes if hi[1]>28 and hi[2]>37]
    assert clear(check)
    print(path, len(boxes), 'members', len(tri), 'faces; store, both lifts, fly shafts, stairs and wardrobes clear')
    sheet = Image.new('RGB', (1800, 1890), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [-.86,.49,1], [5,31,32], 230, None),
        ('tower', [.74,.28,1], [-34,32,92], 104, None),
        ('interior', [.15,.36,-1], [-34,38,93], 23, None),
        ('section', [1,.04,.05], [-34,32,92], 103, (0,-30.3)),
        ('costumes', [.9,.24,.42], [-25,41,92], 26, None),
        ('stairs', [.85,.75,-.4], [-22,37,91], 25, None),
    ]):
        if i:
            x,y,z = tri.mean(axis=1).T
            keep = z>80.39
            if name=='interior':
                keep &= (z>85) & (abs(x+34.3)<7.63) & (y<52)
            if name=='costumes':
                keep &= (x>-27) & (x<-22.5) & (y<44.45) & (y>36)
            if name=='stairs':
                keep &= (x>-26) & (x<-20.11) & (y<44.45) & (y>30)
            t, colors = tri[keep],rgb[keep]
        else:
            t, colors = tri,rgb
        im = view(t, colors, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'kundry-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'PALAS   /   KUNDRY    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'kundry.png')


if __name__ == '__main__':
    main()
