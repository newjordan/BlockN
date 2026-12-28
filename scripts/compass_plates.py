"""OPENBLAS_NUM_THREADS=1 python -m scripts.compass_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.masons_lodge import faults
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'compass.glb'
    expected = None
    if '--reload' not in sys.argv:
        result = build(BuildRequest(product='gothic-cathedral', detail='concept', parameters={'masons_lodge':True}))
        assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status != 'pass']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    errors = list(faults(boxes))
    assert not errors, errors[:8]+errors[-4:]
    print(path, len(boxes), 'members', len(tri), 'faces; cart lane, carving banks, stair, loft and hoist clear')
    sheet = Image.new('RGB', (1800, 1890), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [-.67,.54,-1], [-8,18,-5], 133, None),
        ('yard', [-.66,.4,-1], [-32,11,-24], 60, None),
        ('interior', [.15,.09,-1], [-32,3.5,-22], 19, (2,-26)),
        ('section', [-1,.03,.02], [-32,11,-23], 42, (0,-32)),
        ('hoist', [.22,.14,-1], [-32,10,-30], 19, (2,-31.8)),
        ('tracing', [.2,1,-.36], [-32,7,-18], 20, None),
    ]):
        keep = slice(None) if i==0 else tri[:,:,0].mean(1)<-21
        if name=='tracing':
            keep &= tri[:,:,1].max(1)<8
        im = view(tri[keep], rgb[keep], eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'compass-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'GOTHIC CATHEDRAL   /   THE COMPASS    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'compass.png')


if __name__ == '__main__':
    main()
