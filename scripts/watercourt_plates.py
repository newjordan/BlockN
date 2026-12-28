"""OPENBLAS_NUM_THREADS=1 python -m scripts.watercourt_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.andalusi import Mosque
from core.architecture.watercourt import faults
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'watercourt.glb'
    expected = None
    request = BuildRequest(product="andalusi-mosque", variant="maqsura", detail="concept", parameters={"watercourt": True})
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
    print(path, len(boxes), 'members', len(tri), 'faces; bridges, rills, kiosks and audience hall clear')
    original = tri, rgb
    plan = tri[:,:,1].max(axis=1) < 1
    view(tri[plan], rgb[plan], [0,1,.001], [0,0,Z], 36, (1600,1400)).save(OUT / "watercourt-rills.png")
    sheet = Image.new('RGB', (1800, 1260), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [.68,.83,-1], [0,10,-20], 99, None),
        ('interior', [.13,.28,1], [0,5,Z-19], 21, None),
        ('section', [-1,.28,.07], [0,4,Z-5], 43, (0,0)),
        ('honeycomb', [-1,-.27,.23], [10,4,Z], 16, (0,10)),
    ]):
        tri, rgb = original
        if name in ('interior','honeycomb'):
            keep = tri[:,:,2].mean(axis=1)<Z+(-13 if name=='interior' else 6)
            tri,rgb = tri[keep],rgb[keep]
        im = view(tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'watercourt-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'ANDALUSI   /   FOUR STREAMS    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'watercourt.png')


if __name__ == '__main__':
    main()
