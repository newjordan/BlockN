"""OPENBLAS_NUM_THREADS=1 python -m scripts.melusine_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.germancastles import BAVARIA
from core.architecture.melusine import clear, Bounds
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'melusine.glb'
    expected = None
    if '--reload' not in sys.argv:
        result = build(BuildRequest(product=BAVARIA, seed=41, parameters={'roofline':'dormered-ridge'}))
        assert result.quality.status == 'pass', [(c.code,c.primitive_ids[:5]) for c in result.quality.checks if c.status == 'fail']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    check = [Bounds(lo,hi) for lo,hi in boxes if hi[1]>19 and hi[2]>100]
    assert clear(check)
    print(path, len(boxes), 'members', len(tri), 'faces; promenades, citrus aisles, stairs, quay and navigation clear')
    sheet = Image.new('RGB', (1800, 1890), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [-1,.55,.68], [-4,33,60], 254, None),
        ('terraces', [.56,1,1], [-34,27,126], 79, None),
        ('interior', [.64,.36,1], [-34,31,121], 23, None),
        ('section', [1,.08,.04], [-34,24,127], 72, (0,-32.3)),
        ('grotto', [.12,.14,1], [-34,25,145], 27, None),
        ('descent', [.65,.78,.6], [-24,28,122], 36, None),
    ]):
        if i:
            x,y,z = tri.mean(axis=1).T
            keep = z>104.4
            if name=='interior':
                keep &= (z>117) & (z<124) & (abs(x+34.3)<9) & (y<34) & (y>28)
            if name=='grotto':
                keep &= (z>134.9) & (y<35)
            if name=='descent':
                keep &= (x>-31) & (x<-21.31) & (z<138) & (z>107) & (y>18)
            t, colors = tri[keep],rgb[keep]
        else:
            t, colors = tri,rgb
        im = view(t, colors, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'melusine-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'PALAS   /   MELUSINE    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'melusine.png')


if __name__ == '__main__':
    main()
