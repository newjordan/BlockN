"""OPENBLAS_NUM_THREADS=1 python -m scripts.funduq_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.andalusi import Mosque
from core.architecture.funduq import faults
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'funduq.glb'
    expected = None
    request = BuildRequest(product="andalusi-mosque", variant="maqsura", detail="concept", parameters={"funduq": True})
    if '--reload' not in sys.argv:
        result = build(request)
        assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status == 'fail']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    m = Mosque(request)
    m.plan()
    errors = list(faults(m, boxes))
    assert not errors, errors
    Z = -m.d/2-18
    print(path, len(boxes), 'members', len(tri), 'faces; road, stalls, stairs and lodging clear')
    sheet = Image.new('RGB', (1800, 1260), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [.65,.66,-1], [0,13,-17], 91, None),
        ('interior', [.05,.12,-1], [0,5,Z+1], 32, (2,Z-11)),
        ('section', [-1,.16,.08], [11,5,Z], 31, (0,11)),
        ('arcade', [-1,.23,-.41], [8,5,Z+6], 18, (0,3)),
    ]):
        if name == 'arcade':
            keep = tri[:,:,2].max(axis=1)<Z+11
            tri,rgb = tri[keep],rgb[keep]
        im = view(tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'funduq-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'ANDALUSI   /   THE SAFFRON FUNDUQ    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'funduq.png')


if __name__ == '__main__':
    main()
