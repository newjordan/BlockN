"""OPENBLAS_NUM_THREADS=1 python -m scripts.meteora_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.byzantine import Church, choir_clear
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'meteora.glb'
    expected = None
    request = BuildRequest(product='byzantine-church', variant='five-dome', detail='concept',
                           width=26, height=35, depth=40, bays=16, parameters={"triconch": True, 'lavra': True})
    if '--reload' not in sys.argv:
        result = build(request)
        assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status == 'fail']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    c = Church(request)
    c.plan()
    assert choir_clear(c, boxes)
    from core.architecture.meteora import DATUM, west, faults
    assert not list(faults(c, boxes)), list(faults(c, boxes))[:3]
    print(path, len(boxes), 'members', len(tri), 'faces; pilgrim stair, walks, cistern and shaft clear')
    tri[:,:,1] -= DATUM
    z = west(c)
    sheet = Image.new('RGB', (1800, 1890), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [-.6,.38,-1], [0,0,z+4], 125, None),
        ('ascent', [.33,.58,-1], [0,-12,z-28], 58, None),
        ('interior', [-.28,.22,-1], [0,14,z+19], 52, (2,z+15)),
        ('section', [-1,0,0], [0,0,z+4], 108, (0,0)),
        ('cistern', [.16,.13,-1], [0,-4,z-13], 26, (2,z-17)),
        ('court', [-.35,.77,-1], [0,4,z-11], 48, None),
    ]):
        keep = slice(None)
        if i==1:
            keep = tri[:,:,2].mean(1)<z-23.99
        if i==4:
            keep = tri[:,:,1].mean(1)<1.3
        im = view(tri[keep], rgb[keep], eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'meteora-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'BYZANTINE   /   METEORA    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'meteora.png')


if __name__ == '__main__':
    main()
