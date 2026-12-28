"""OPENBLAS_NUM_THREADS=1 python -m scripts.chasuble_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.chasuble import faults
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'chasuble.glb'
    request = BuildRequest(product='gothic-cathedral', detail='concept', parameters={'sacristy':True})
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
    print(path, len(boxes), 'members', len(tri), 'faces; transept, 32 rises, library and apse clear')
    sheet = Image.new('RGB', (1800, 1890), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [1,.61,-1], [16,19,1], 114, None),
        ('court', [.63,.38,-1], [37,8,z-2], 49, None),
        ('interior', [-1,.09,-.18], [35,9,z], 33, (0,21)),
        ('section', [0,0,-1], [37,8,z], 42, (2,z+.15)),
        ('library', [-.35,.42,-1], [40,8,z], 25, (2,z-3.9)),
        ('spiral', [.54,.68,-1], [35,4,z-8], 17, (2,z-11.6)),
    ]):
        mid = tri.mean(1)
        keep = slice(None) if i==0 else mid[:,0]>16.4
        if name=='spiral':
            keep &= (mid[:,1]<9) & (mid[:,1]>.46) & (mid[:,0]>32) & (mid[:,0]<38) & (mid[:,2]<z-5)
        im = view(tri[keep], rgb[keep], eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'chasuble-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'GOTHIC CATHEDRAL   /   CHASUBLE    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'chasuble.png')


if __name__ == '__main__':
    main()
