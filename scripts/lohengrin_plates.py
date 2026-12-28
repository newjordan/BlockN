"""OPENBLAS_NUM_THREADS=1 python -m scripts.lohengrin_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.germancastles import BAVARIA
from core.architecture.lohengrin import clear, Bounds
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'lohengrin.glb'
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
    print(path, len(boxes), 'members', len(tri), 'faces; winter garden, stalls, royal boxes, stage and store clear')
    sheet = Image.new('RGB', (1800, 1890), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [-.86,.49,1], [8,31,21], 218, None),
        ('theatre', [.74,.28,1], [-34,25,62], 96, None),
        ('interior', [-.12,.32,-1], [-34,39,63], 27, (2,50)),
        ('section', [-1,.05,.08], [-34,26,62], 82, (0,-34.3)),
        ('stalls', [.2,.43,1], [-34,38,57], 24, None),
        ('backstage', [.73,.66,1], [-25,32,72], 22, None),
    ]):
        if i:
            keep = tri[:,:,2].mean(axis=1)>43.59
            if name in ('stalls','interior'):
                keep &= tri[:,:,1].max(axis=1)<44.86
            if name=='interior':
                keep &= (tri[:,:,0].min(axis=1)>-43) & (tri[:,:,0].max(axis=1)<-25.6)
            if name=='stalls':
                keep &= tri[:,:,2].mean(axis=1)<66
            if name=='backstage':
                keep &= (tri[:,:,1].max(axis=1)<34.06) & (tri[:,:,0].min(axis=1)>-34.5) & (tri[:,:,2].max(axis=1)<79.6)
            t, colors = tri[keep],rgb[keep]
        else:
            t, colors = tri,rgb
        im = view(t, colors, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'lohengrin-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'PALAS   /   LOHENGRIN    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'lohengrin.png')


if __name__ == '__main__':
    main()
