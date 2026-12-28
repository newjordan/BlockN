"""OPENBLAS_NUM_THREADS=1 python -m scripts.kagit_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.kagit import faults
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'kagit.glb'
    expected = None
    request = BuildRequest(product="ottoman-mosque", variant="imperial", width=42, height=60, depth=72, bays=20, detail="concept", parameters={"kagit":True})
    if '--reload' not in sys.argv:
        result = build(request)
        assert result.quality.status == 'pass', [(c.code,c.primitive_ids[:5]) for c in result.quality.checks if c.status == 'fail']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    assert not (errors := list(faults(boxes))), errors
    print(path, len(boxes), 'members', len(tri), 'faces; leat, falls, stores, stairs and drying courts clear')
    sheet = Image.new('RGB', (1800, 1890), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [.58,.46,-1], [38,20,-13], 175, None),
        ('mill', [.48,.42,-1], [64,11,-23.4], 96, None),
        ('interior', [-.3,.23,-1], [50,6,-23.4], 28, (2,-32)),
        ('section', [-1,.02,.01], [50,15,-23.4], 58, (0,50)),
        ('courts', [-.56,.48,-1], [50,5,-40], 43, None),
        ('stocks', [-.4,.35,-1], [49,3,-18.4], 20, (2,-22)),
    ]):
        keep = slice(None) if not i else tri[:,:,0].min(axis=1)>21
        if name in ('interior','stocks'):
            keep &= (tri[:,:,0].min(axis=1)>=40.49) & (tri[:,:,0].max(axis=1)<=60.51)
            keep &= (tri[:,:,1].max(axis=1)<=12.01) & (tri[:,:,2].max(axis=1)<=-12.89)
        if name == 'courts':
            keep &= tri[:,:,2].mean(axis=1)<-34
        im = view(tri[keep], rgb[keep], eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'kagit-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'IMPERIAL   /   KAGIT   /   PAPER MILL    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'kagit.png')


if __name__ == '__main__':
    main()
