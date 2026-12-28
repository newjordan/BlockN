"""OPENBLAS_NUM_THREADS=1 python -m scripts.aurelia_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.aurelia import faults, route
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'aurelia.glb'
    request = BuildRequest(product='gothic-cathedral', detail='concept', parameters={'aurelia':True})
    from core.architecture.aurelia import Z as z
    expected = None
    if '--reload' not in sys.argv:
        result = build(request)
        assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status != 'pass']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    tri[:,:,1] -= 3.95
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    errors = list(faults(tri))
    assert not errors, errors[:4]
    print(path, len(boxes), 'members', len(tri), 'faces; ', len(list(route())), 'circulation samples clear')
    sheet = Image.new('RGB', (1800, 1890), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [1,.65,-1], [0,16,-14], 147, None),
        ('rotunda', [.38,.23,-1], [0,14,z], 59, None),
        ('interior', [.15,.12,-1], [0,7,z], 32, (2,z-2)),
        ('section', [0,0,-1], [0,13.5,z], 56, (2,z+.04)),
        ('crypt', [.2,.22,-1], [0,-1,z-1], 9, (2,z-5)),
        ('ambulatory', [.12,1,-.3], [0,1,z], 41, None),
    ]):
        mid = tri.mean(1)
        keep = slice(None) if i==0 else mid[:,2]<z+25.95
        if i==4:
            keep &= (mid[:,1]<1)&(abs(mid[:,0])<2.5)
        if i==5:
            keep &= mid[:,1]<5
        im = view(tri[keep], rgb[keep], eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'aurelia-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'GOTHIC CATHEDRAL   /   AURELIA    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'aurelia.png')


if __name__ == '__main__':
    main()
