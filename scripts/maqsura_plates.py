"""OPENBLAS_NUM_THREADS=1 python -m scripts.maqsura_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.andalusi import Mosque, maqsura_clear
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'maqsura.glb'
    expected = None
    request = BuildRequest(product='andalusi-mosque', variant='maqsura', detail='concept',
                           width=48, height=48, depth=64, bays=15, levels=9)
    if '--reload' not in sys.argv:
        result = build(request)
        assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status == 'fail']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    c = Mosque(request)
    c.plan()
    assert maqsura_clear(c, boxes)
    print(path, len(boxes), 'members', len(tri), 'faces; central passage and three octagram axes clear')
    z = c.zc[-2]+c.bay/2
    sheet = Image.new('RGB', (1800, 1260), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [1,.82,-1], [0,13,0], 99, None),
        ('interior', [.27,.045,-1], [0,5.6,14], 21, (2,10)),
        ('section', [0,0,-1], [0,6.4,z], 26, (2,z)),
        ('octagram', [0,-1,-.015], [0,10,z], 10, (1,c.crown2z-.02)),
    ]):
        if name == 'octagram':
            mask = tri[:,:,1].max(axis=1)>cut[1]
            im = view(tri[mask], rgb[mask], eye, center, span, (1800,1200))
        else:
            im = view(tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'maqsura-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'ANDALUSI   /   MAQSURA    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'maqsura.png')


if __name__ == '__main__':
    main()
