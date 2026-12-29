"""OPENBLAS_NUM_THREADS=1 python -m scripts.cierges_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.cierges import faults, route
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'cierges.glb'
    request = BuildRequest(product='gothic-cathedral', detail='concept', parameters={'cierges':True})
    z = -23.648
    expected = None
    if '--reload' not in sys.argv:
        result = build(request)
        assert result.quality.status == 'pass', [(c.code,str(c)[:450]) for c in result.quality.checks if c.status != 'pass']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    errors = list(faults(tri))
    assert not errors, errors[:4]
    print(path, len(boxes), 'members', len(tri), 'faces; ', len(list(route())), 'circulation samples clear')
    sheet = Image.new('RGB', (1800, 2520), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [.57,.51,-1], [29,18,-10], 140, None),
        ('hall', [.5,.26,-1], [54,18,z], 71, None),
        ('interior', [-1,.15,.26], [55,22,z], 42, (0,48)),
        ('section', [0,.03,-1], [54,18,z], 60, (2,z-6)),
        ('ascent', [.4,.5,-1], [54,19,z-12], 46, (2,z-13)),
        ('crossing', [-.25,.08,-1], [0,12,5.7024], 22, (2,1)),
        ('dipping', [-.37,.23,-1], [51,17,z-6], 12, (2,z-8)),
        ('crown', [.36,.52,-1], [0,10,5.7024], 8, None),
    ]):
        mid = tri.mean(1)
        keep = mid[:,0]>35 if i else slice(None)
        if i in (5,7):
            keep = (abs(mid[:,0])<4)&(abs(mid[:,2]-5.7024)<5)
        if i==7:
            keep &= (abs(mid[:,0])<2.2)&(abs(mid[:,2]-5.7024)<2.2)&(mid[:,1]<13)
        if i==4:
            keep &= (mid[:,2]<z-9)&(mid[:,1]<25)
        if i==6:
            keep &= (mid[:,2]<z-3)&(mid[:,1]<23)
        im = view(tri[keep], rgb[keep], eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'cierges-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'GOTHIC CATHEDRAL   /   LES CIERGES    /    {name.upper()}', font_size=17)
    sheet.resize((810,1134)).save(OUT / "cierges-preview.png")
    sheet.save(OUT / 'cierges.png')


if __name__ == '__main__':
    main()
