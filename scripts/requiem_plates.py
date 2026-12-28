"""OPENBLAS_NUM_THREADS=1 python -m scripts.requiem_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.requiem import faults
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'requiem.glb'
    request = BuildRequest(product='gothic-cathedral', detail='concept', parameters={'ossuary':True})
    from core.architecture.cathedral import Cathedral
    z = Cathedral(request).cross
    expected = None
    if '--reload' not in sys.argv:
        result = build(request)
        assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status != 'pass']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    errors = list(faults(tri,z))
    assert not errors, errors[:4]
    print(path, len(boxes), 'members', len(tri), 'faces; transept, 50 rises, chantry and ossuary clear')
    sheet = Image.new('RGB', (1800, 1890), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [1,.61,-1], [16,19,1], 114, None),
        ('garth', [.56,.66,-1], [35,6,z], 53, None),
        ('interior', [-.2,.14,-1], [47,6,z-3], 18, (2,z-9)),
        ('section', [0,0,-1], [35,7,z], 36, (2,z+.15)),
        ('danse', [.12,.1,-1], [39.8,7,z-14], 8, None),
        ('chantry', [-1,.23,-.24], [34,7,z], 27, (0,33)),
    ]):
        mid = tri.mean(1)
        keep = slice(None) if i==0 else mid[:,0]>18
        if name=="danse":
            keep &= mid[:,2]<z-13
        if name=='interior':
            keep &= mid[:,0]>43
        if name=='chantry':
            keep &= mid[:,0]<40
        im = view(tri[keep], rgb[keep], eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'requiem-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'GOTHIC CATHEDRAL   /   REQUIEM    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'requiem.png')


if __name__ == '__main__':
    main()
