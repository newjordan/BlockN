"""OPENBLAS_NUM_THREADS=1 python -m scripts.feretory_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.feretory import faults, route
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'feretory.glb'
    request = BuildRequest(product='gothic-cathedral', detail='concept', parameters={'feretory':True})
    from core.architecture.feretory import Z as z
    expected = None
    if '--reload' not in sys.argv:
        result = build(request)
        assert result.quality.status == 'pass', [(c.code,str(c)[:450]) for c in result.quality.checks if c.status != 'pass']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    tri[:,:,1] -= 4.95
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    errors = list(faults(tri))
    assert not errors, errors[:4]
    print(path, len(boxes), 'members', len(tri), 'faces; ', len(list(route())), 'circulation samples clear')
    sheet = Image.new('RGB', (1800, 2520), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [1,.65,1], [0,16,22], 172, None),
        ('lantern', [.48,.25,-1], [0,19,z], 84, None),
        ('interior', [.18,.18,-1], [0,6,z], 24, (2,z-5)),
        ('section', [1,0,0], [0,10,58], 75, (0,.04)),
        ('crypt', [.22,.16,-1], [0,-2,z], 19, (2,67)),
        ('bridges', [1,.2,.2], [0,2,52], 40, None),
        ('wheel', [.52,.5,-1], [0,5,z], 18, None),
        ('descent', [.32,1,-.25], [0,0,z], 40, None),
    ]):
        mid = tri.mean(1)
        keep = slice(None) if i==0 else mid[:,2]>32
        if i in (1,2,4,6,7):
            keep &= mid[:,2]>=63
        if i==4:
            keep &= mid[:,1]<0
        if i==6:
            keep &= (abs(mid[:,0])<5)&(abs(mid[:,2]-z)<5)&(mid[:,1]<11)
        if i==7:
            keep &= mid[:,1]<2
        im = view(tri[keep], rgb[keep], eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'feretory-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'GOTHIC CATHEDRAL   /   FERETORY    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'feretory.png')


if __name__ == '__main__':
    main()
