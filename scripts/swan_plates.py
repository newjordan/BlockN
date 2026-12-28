"""OPENBLAS_NUM_THREADS=1 python -m scripts.red_gate_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.germancastles import BAVARIA
from core.architecture.carriage import clear as red_gate
from core.architecture.coachcourt import clear, Bounds
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'swan.glb'
    expected = None
    if '--reload' not in sys.argv:
        result = build(BuildRequest(product=BAVARIA, seed=41, parameters={'roofline':'dormered-ridge'}))
        assert result.quality.status == 'pass', [(c.code,c.primitive_ids[:5]) for c in result.quality.checks if c.status == 'fail']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    # Test the surveyed rock face by face instead of treating its bounds as solid.
    check = [Bounds(lo,hi) for lo,hi in boxes if hi[0]-lo[0]<150]
    check.extend(Bounds(t.min(0),t.max(0)) for t in tri[(tri[:,:,1].min(1)<20) & (tri[:,:,0].min(1)>32)])
    assert clear(check) and red_gate(check)
    print(path, len(boxes), 'members', len(tri), 'faces; both ramps, turning room, loggia, 240 rises and Palas link clear')
    sheet = Image.new('RGB', (1800, 1890), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [.54,.43,-1], [31,35,0], 226, None),
        ('interior', [-1,.14,-.13], [123,21,0], 26, (0,117)),
        ('section', [0,0,-1], [106,17,5], 79, (2,5)),
        ('loggia', [1,.26,-.55], [126,19,0], 53, None),
        ('barrel', [-1,.12,-.11], [91,16,5], 11, (0,87)),
        ('viaduct', [.39,.21,-1], [102,16,0], 82, None),
    ]):
        im = view(tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'swan-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'PALAS   /   SWAN COURT    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'swan.png')


if __name__ == '__main__':
    main()
