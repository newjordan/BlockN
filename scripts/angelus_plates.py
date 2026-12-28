"""OPENBLAS_NUM_THREADS=1 python -m scripts.angelus_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.angelus import faults
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'angelus.glb'
    request = BuildRequest(product='gothic-cathedral', detail='concept', parameters={'angelus':True})
    from core.architecture.angelus import Z as z
    expected = None
    if '--reload' not in sys.argv:
        result = build(request)
        assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status != 'pass']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    errors = list(faults(tri))
    assert not errors, errors[:4]
    print(path, len(boxes), 'members', len(tri), 'faces; procession, 120 rises, bridge and bell floors clear')
    sheet = Image.new('RGB', (1800, 1890), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [1,.65,-1], [0,18,-9], 127, None),
        ('westwork', [.38,.23,-1], [0,18,z], 66, None),
        ('interior', [.15,.12,-1], [0,13,z], 40, (2,z-4)),
        ('section', [0,0,-1], [0,15,z], 49, (2,z+.04)),
        ('bell', [.31,.17,-1], [10,16,z], 13, (2,z-4)),
        ('crowns', [.35,.3,-1], [0,28,z], 41, None),
    ]):
        mid = tri.mean(1)
        keep = slice(None) if i==0 else mid[:,2]<z+17.9
        im = view(tri[keep], rgb[keep], eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'angelus-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'GOTHIC CATHEDRAL   /   ANGELUS    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'angelus.png')


if __name__ == '__main__':
    main()
