"""OPENBLAS_NUM_THREADS=1 python -m scripts.tersane_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.tersane import faults
from core.architecture.kagit import faults as mill_faults
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'tersane.glb'
    expected = None
    request = BuildRequest(product="ottoman-mosque", variant="imperial", width=42, height=60, depth=72, bays=20, detail="concept", parameters={"tersane":True})
    if '--reload' not in sys.argv:
        result = build(request)
        assert result.quality.status == 'pass', [(c.code,c.primitive_ids[:5]) for c in result.quality.checks if c.status == 'fail']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    assert not (errors := list(faults(boxes))+list(mill_faults(boxes-[0,4.6,0]))), errors
    print(path, len(boxes), 'members', len(tri), 'faces; mill, launch channels, rope stairs, rotunda and aqueduct clear')
    sheet = Image.new('RGB', (1800, 1890), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [.48,.46,-1], [77,17,-17], 235, None),
        ('arsenal', [1,.76,-.48], [139,5,-4.4], 86, None),
        ('interior', [-.18,.18,-1], [122,8,-4.4], 29, (2,-7)),
        ('section', [.04,.06,-1], [141,5,2.6], 73, (2,2.6)),
        ('stairs', [.56,.54,-1], [141,4,-19.4], 52, None),
        ('slips', [1,.25,-.16], [151,3,-4.4], 52, None),
    ]):
        keep = slice(None) if not i else tri[:,:,0].min(axis=1)>109.9
        if name == 'interior':
            keep &= tri[:,:,0].max(axis=1)<132
        if name == 'stairs':
            keep &= tri[:,:,2].max(axis=1)<-16
        center[1] += 4.6
        im = view(tri[keep], rgb[keep], eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'tersane-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'IMPERIAL   /   TERSANE   /   NAVAL YARD    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'tersane.png')


if __name__ == '__main__':
    main()
