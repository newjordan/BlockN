"""OPENBLAS_NUM_THREADS=1 python -m scripts.undine_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.germancastles import BAVARIA
from core.architecture.undine import clear, Bounds, route
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'undine.glb'
    expected = None
    if '--reload' not in sys.argv:
        result = build(BuildRequest(product=BAVARIA, seed=41, parameters={'roofline':'dormered-ridge'}))
        assert result.quality.status == 'pass', [(c.code,c.primitive_ids[:5]) for c in result.quality.checks if c.status == 'fail']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path, inks={
        'lake': (45,168,185), 'stream': (95,208,218), 'gold': (230,161,55),
        'lapis': (47,88,139), 'serpent': (63,132,104), 'rib': (210,173,122),
    })
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    check = [Bounds(lo,hi) for lo,hi in boxes if hi[1]>19 and hi[2]>100]
    assert clear(check)
    print(path, len(boxes), 'members', len(tri), 'faces; ', len(list(route())), 'bath routes clear')
    sheet = Image.new('RGB', (1800, 1890), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [-1,.57,.55], [-12,32,106], 355, None),
        ('palace', [1,.52,.77], [-34,25,221], 107, None),
        ('interior', [.19,.38,-1], [-34,33,241], 36, None),
        ('section', [1,.08,.04], [-34,25,222], 79, (0,-34)),
        ('fonts', [.68,.55,-1], [-46,35,210], 50, None),
        ('descent', [.38,.82,1], [-34,34,210], 55, None),
    ]):
        if i:
            x,y,z = tri.mean(axis=1).T
            keep = z>191.401
            if name=='interior':
                keep &= (z>226) & (y<40) & (y>24)
            if name=='fonts':
                keep &= (x<-41.3) & (z<224) & (z>197) & (y>25) & (y<44.9)
            if name=='descent':
                keep &= (z<224) & (abs(x+34.3)<5.59) & (y>25)
            t, colors = tri[keep],rgb[keep]
        else:
            t, colors = tri,rgb
        im = view(t, colors, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'undine-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'PALAS   /   UNDINE    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'undine.png')


if __name__ == '__main__':
    main()
