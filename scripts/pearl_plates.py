"""OPENBLAS_NUM_THREADS=1 python -m scripts.pearl_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.halvet import faults
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'pearl.glb'
    expected = None
    request = BuildRequest(product="ottoman-mosque", variant="imperial", width=42, height=60, depth=72, bays=20, detail="concept", parameters={"pearl":True})
    if '--reload' not in sys.argv:
        result = build(request)
        assert result.quality.status == 'pass', [(c.code,c.primitive_ids[:5]) for c in result.quality.checks if c.status == 'fail']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    assert not (errors := list(faults(boxes))), errors
    print(path, len(boxes), 'members', len(tri), 'faces; gate, stair, halvet routes, nine eyes, furnace and fourteen fire races clear')
    sheet = Image.new('RGB', (1800, 1890), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [1,.68,-.74], [13,21,-5], 146, None),
        ('domes', [.42,1,-.83], [43,6,-23.4], 52, None),
        ('interior', [-1,.19,.09], [44,7.8,-23.4], 24, (0,41)),
        ('section', [-1,.04,.01], [43,8,-22], 39, (0,43)),
        ('halvet', [-.82,.35,-.23], [54,6,-13.4], 15, (0,52)),
        ('furnace', [.04,.1,-1], [43,2,-7], 16, (2,-9)),
    ]):
        keep = slice(None) if not i else tri[:,:,0].min(axis=1)>21
        im = view(tri[keep], rgb[keep], eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'pearl-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'IMPERIAL   /   PEARL BATH    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'pearl.png')


if __name__ == '__main__':
    main()
