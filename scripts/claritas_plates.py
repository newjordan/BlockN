"""OPENBLAS_NUM_THREADS=1 python -m scripts.claritas_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.claritas import faults, route
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'claritas.glb'
    request = BuildRequest(product='gothic-cathedral', detail='concept', parameters={'claritas':True})
    from core.architecture.claritas import Z as z
    expected = None
    if '--reload' not in sys.argv:
        result = build(request)
        assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status != 'pass']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    tri[:,:,1] -= 4.95
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    errors = list(faults(tri))
    assert not errors, errors[:4]
    print(path, len(boxes), 'members', len(tri), 'faces; ', len(list(route())), 'circulation samples clear')
    sheet = Image.new('RGB', (1800, 1890), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [1,.65,1], [0,16,22], 166, None),
        ('lantern', [.42,.32,1], [0,19,z], 84, None),
        ('interior', [.15,.12,-1], [0,9,z], 40, (2,z-.5)),
        ('section', [0,0,-1], [0,20,z], 81, (2,z+.04)),
        ('crypt', [1,.13,.25], [0,-2.5,z], 17, (0,-6)),
        ('chapels', [.12,1,-.3], [0,1,z+4], 58, None),
    ]):
        mid = tri.mean(1)
        keep = slice(None) if i==0 else mid[:,2]>z-26
        if i==4:
            keep &= (mid[:,1]<0)&(abs(mid[:,2]-z)<2.2)&(mid[:,0]<10)
        if i==5:
            keep &= mid[:,1]<6
        im = view(tri[keep], rgb[keep], eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'claritas-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'GOTHIC CATHEDRAL   /   CLARITAS    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'claritas.png')


if __name__ == '__main__':
    main()
