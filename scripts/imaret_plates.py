"""OPENBLAS_NUM_THREADS=1 python -m scripts.imaret_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.imaret import faults
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'imaret.glb'
    expected = None
    request = BuildRequest(product="ottoman-mosque", variant="imperial", width=42, height=60, depth=72, bays=20, detail="concept", parameters={"imaret":True})
    if '--reload' not in sys.argv:
        result = build(request)
        assert result.quality.status == 'pass', [(c.code,c.primitive_ids[:5]) for c in result.quality.checks if c.status == 'fail']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    assert not (errors := list(faults(boxes))), errors
    print(path, len(boxes), 'members', len(tri), 'faces; gate, queue, cook aisles, six fireboxes and smoke paths clear')
    sheet = Image.new('RGB', (1800, 1260), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [1,.68,-.74], [11,22,0], 138, None),
        ('interior', [-1,.16,.07], [32,4,-13.4], 15, (0,28)),
        ('section', [-1,.06,.03], [42,6.5,-13.4], 36, (0,42)),
        ('arcade', [.04,.12,-1], [24.4,3.7,-21], 11, (2,-25)),
    ]):
        keep = tri[:,:,0].min(axis=1)>20 if name=="arcade" else slice(None)
        im = view(tri[keep], rgb[keep], eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'imaret-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'IMPERIAL   /   SIX HEARTHS    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'imaret.png')


if __name__ == '__main__':
    main()
