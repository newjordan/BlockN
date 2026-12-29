"""OPENBLAS_NUM_THREADS=1 python -m scripts.pontcharite_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.pontcharite import faults, route
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'pontcharite.glb'
    request = BuildRequest(product='gothic-cathedral', detail='concept', parameters={'pontcharite':True})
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
        ('exterior', [.58,.52,-1], [35,16,-10], 155, None),
        ('river', [.45,.2,-1], [65,18,z], 80, None),
        ('interior', [-1,.12,.08], [68,21,z-9], 29, (0,60)),
        ('section', [0,.04,-1], [64,18,z], 70, (2,z-9)),
        ('stair', [.3,.58,-1], [56,7,z], 44, None),
        ('crossing', [.26,.35,-1], [26,9,z], 41, None),
        ('crypt', [-1,.15,.24], [79,7,z], 22, (0,74)),
        ('ferry', [1,.34,-.38], [88,7,z], 31, None),
    ]):
        mid = tri.mean(1)
        keep = slice(None) if i==0 else mid[:,0]>7
        if i in (1,2,3,4,6,7):
            keep &= mid[:,0]>=36
        if i==2:
            keep &= (mid[:,2]<z-3)&(mid[:,1]<30)
        if i in (4,6):
            keep &= (abs(mid[:,2]-z)<3.01)&(mid[:,1]<15)
        im = view(tri[keep], rgb[keep], eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'pontcharite-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'GOTHIC CATHEDRAL   /   PONT DE CHARITÉ    /    {name.upper()}', font_size=17)
    sheet.resize((810,1134)).save(OUT / "pontcharite-preview.png")
    sheet.save(OUT / 'pontcharite.png')


if __name__ == '__main__':
    main()
