"""OPENBLAS_NUM_THREADS=1 python -m scripts.sirat_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.sirat import faults
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'sirat.glb'
    expected = None
    request = BuildRequest(product="ottoman-mosque", variant="imperial", width=42, height=60, depth=72, bays=20, detail="concept", parameters={"sirat":True})
    if '--reload' not in sys.argv:
        result = build(request)
        assert result.quality.status == 'pass', [(c.code,c.primitive_ids[:5]) for c in result.quality.checks if c.status == 'fail']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    assert not (errors := list(faults(boxes))), errors
    print(path, len(boxes), 'members', len(tri), 'faces; ramps, lodgings, mosque, navigation and cistern stairs clear')
    sheet = Image.new('RGB', (1800, 1890), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [.56,.52,-1], [53,15,-12], 189, None),
        ('river', [-.21,.19,-1], [78,1,-23.4], 123, None),
        ('interior', [-.23,.26,-1], [78,11.8,-23.4], 30, (2,-24.8)),
        ('section', [.02,.06,-1], [78,1,-23.4], 121, (2,-23.4)),
        ('cistern', [.24,.55,1], [38,-6,-20], 38, None),
        ('rooms', [-.6,.55,-1], [57,6,-17], 29, None),
    ]):
        keep = slice(None) if not i else tri[:,:,0].min(axis=1)>21.01
        if name == 'cistern':
            keep &= (tri[:,:,0].max(axis=1)<50.01) & (tri[:,:,1].mean(axis=1)<9.72) & (tri[:,:,2].mean(axis=1)>-27)
        if name == 'rooms':
            keep &= (tri[:,:,0].max(axis=1)<66) & (tri[:,:,2].mean(axis=1)>-23.4)
        if name == 'interior':
            keep &= abs(tri[:,:,0].mean(axis=1)-78)<9
        center[1] += 14
        im = view(tri[keep], rgb[keep], eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'sirat-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'IMPERIAL   /   SIRAT   /   CARAVAN INN    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'sirat.png')


if __name__ == '__main__':
    main()
