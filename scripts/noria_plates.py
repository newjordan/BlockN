"""OPENBLAS_NUM_THREADS=1 python -m scripts.noria_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.andalusi import Mosque
from core.architecture.albolafia import RISE, faults
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'noria.glb'
    expected = None
    request = BuildRequest(product="andalusi-mosque", variant="maqsura", detail="concept", parameters={"noria": True})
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
    m.y_f += RISE
    errors = list(faults(m, boxes))
    assert not errors, errors
    Z = -m.d/2-18
    print(path, len(boxes), 'members', len(tri), 'faces; lower gallery, stair, inspection walk and trough clear')
    original = tri, rgb
    view(tri, rgb, [.45,.73,-1], [25,RISE+4,Z-3], 28, (1800,1200), (0,16)).save(OUT / 'noria-stair.png')
    sheet = Image.new('RGB', (1800, 1260), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [.83,.68,-1], [15,10,-16], 112, None),
        ('interior', [-1,.07,-.105], [32,7.8,Z], 11, (0,28)),
        ('section', [-.1,.19,-1], [35,3,Z], 46, (2,Z)),
        ('wheel', [.24,.2,-1], [46,1,Z], 24, None),
    ]):
        tri, rgb = original
        if name != 'exterior':
            keep = (tri[:,:,0].min(1)>15.99) & (tri[:,:,2].mean(1)<Z+5.1)
            if name == 'interior':
                keep &= tri[:,:,2].min(1)>Z-3.01
            tri,rgb = tri[keep],rgb[keep]
        center[1] += RISE
        im = view(tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'noria-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'ANDALUSI   /   ALBOLAFIA    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'noria.png')


if __name__ == '__main__':
    main()
