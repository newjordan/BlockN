"""OPENBLAS_NUM_THREADS=1 python -m scripts.mortuaire_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.mortuaire import faults, route
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'mortuaire.glb'
    request = BuildRequest(product='gothic-cathedral', detail='concept', parameters={'mortuaire':True})
    from core.architecture.mortuaire import Z as z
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
        ('exterior', [1,.54,.48], [0,14,30], 172, None),
        ('lantern', [.48,.24,-1], [0,16,z], 78, None),
        ('interior', [.18,.18,-1], [0,1,z], 27, (2,z-5)),
        ('section', [-1,.03,0], [0,15,66], 92, (0,.04)),
        ('loculi', [.24,.26,-1], [0,-3,z+12], 12, (2,z+9)),
        ('crossing', [1,.2,.2], [0,-2,52], 43, None),
        ('cage', [.52,.26,-1], [0,15,z], 24, None),
        ('plan', [.01,1,-.04], [0,-6,z], 52, None),
    ]):
        mid = tri.mean(1)
        keep = slice(None) if i==0 else mid[:,2]>32
        if i in (1,2,4,6,7):
            keep &= mid[:,2]>=69
        if i==4:
            keep &= mid[:,1]<1
        if i==5:
            keep &= (mid[:,2]<70)&(abs(mid[:,0])<3.6)&(mid[:,1]<6)&((mid[:,2]<68)|(mid[:,1]<0))
        if i==7:
            keep &= mid[:,1]<-1
        im = view(tri[keep], rgb[keep], eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'mortuaire-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'GOTHIC CATHEDRAL   /   MORTUAIRE    /    {name.upper()}', font_size=17)
    sheet.save(OUT / "mortuaire.png")
    sheet.thumbnail((840,1176))
    sheet.save(OUT / "mortuaire-preview.png")


if __name__ == '__main__':
    main()
