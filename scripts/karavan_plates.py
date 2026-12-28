"""OPENBLAS_NUM_THREADS=1 python -m scripts.karavan_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.karavan import faults
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'karavan.glb'
    expected = None
    request = BuildRequest(product="ottoman-mosque", variant="imperial", width=42, height=60, depth=72, bays=20, detail="concept", parameters={"karavan":True})
    if '--reload' not in sys.argv:
        result = build(request)
        assert result.quality.status == 'pass', [(c.code,c.primitive_ids[:5]) for c in result.quality.checks if c.status == 'fail']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    assert not (errors := list(faults(boxes))), errors
    print(path, len(boxes), 'members', len(tri), 'faces; toll, feeder, both stairs, fourteen stables and fourteen cells clear')
    sheet = Image.new('RGB', (1800, 1890), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [1,.62,-1], [39,21,-12], 184, None),
        ('court', [.35,1,-.62], [56,5,-23.4], 94, None),
        ('interior', [-.24,.21,-1], [60,5,-11], 42, (2,-22)),
        ('section', [-1,.06,.02], [61,5,-23.4], 52, (0,61)),
        ('toll', [-.1,.06,-1], [34,10,-23.4], 36, (2,-23.4)),
        ('feeder', [.48,.46,-1], [92,4,-23.4], 48, None),
    ]):
        keep = slice(None) if not i else tri[:,:,0].min(axis=1)>21
        if name == 'feeder':
            keep &= abs(tri[:,:,2].mean(axis=1)+23.4)<3.9
        im = view(tri[keep], rgb[keep], eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'karavan-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'IMPERIAL   /   SEVEN KEYS HAN    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'karavan.png')


if __name__ == '__main__':
    main()
