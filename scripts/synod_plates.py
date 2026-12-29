"""OPENBLAS_NUM_THREADS=1 python -m scripts.synod_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.synod import faults, route
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'synod.glb'
    request = BuildRequest(product='gothic-cathedral', detail='concept', parameters={'synod':True})
    z = 5.7024
    expected = None
    if '--reload' not in sys.argv:
        result = build(request)
        assert result.quality.status == 'pass', [(c.code,str(c)[:450]) for c in result.quality.checks if c.status != 'pass']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    tri[:,:,1] -= 9.55
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    errors = list(faults(tri))
    assert not errors, errors[:4]
    print(path, len(boxes), 'members', len(tri), 'faces; ', len(list(route())), 'circulation samples clear')
    sheet = Image.new('RGB', (1800, 2520), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [.55,.59,-1], [27,12,2], 132, None),
        ('court', [1,.36,-1], [60,10,z], 70, None),
        ('interior', [-1,.19,.15], [65,8,z], 34, (0,53)),
        ('section', [0,.02,-1], [48,7,z], 74, (2,z)),
        ('crypt', [-1,.15,.28], [64,-2,z], 26, (0,58)),
        ('crossing', [.3,.25,-1], [33,0,z], 42, None),
        ('cathedra', [-1,.24,-.45], [74,5,z], 22, (0,70)),
        ('descent', [.24,1,-.3], [63,0,z], 48, None),
    ]):
        mid = tri.mean(1)
        keep = slice(None) if i==0 else mid[:,0]>16
        if i in (1,2,4,6,7):
            keep &= mid[:,0]>=47
        if i==4:
            keep &= mid[:,1]<0
        if i==7:
            keep &= mid[:,1]<2
        im = view(tri[keep], rgb[keep], eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'synod-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'GOTHIC CATHEDRAL   /   CURIA    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'synod.png')


if __name__ == '__main__':
    main()
