"""OPENBLAS_NUM_THREADS=1 python -m scripts.chasse_plates [--reload]"""
from pathlib import Path
import sys
import numpy as np

from core.architecture import BuildRequest, build
from core.architecture.chasse import faults, route
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'chasse.glb'
    request = BuildRequest(product='gothic-cathedral', detail='concept', parameters={'chasse':True})
    from core.architecture.chasse import Z as z
    expected = None
    if '--reload' not in sys.argv:
        result = build(request)
        assert result.quality.status == 'pass', [(c.code,str(c)[:450]) for c in result.quality.checks if c.status != 'pass']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    tri[:,:,1] -= 21.55
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    errors = list(faults(tri))
    assert not errors, errors[:4]
    print(path, len(boxes), 'members', len(tri), 'faces; ', len(list(route())), 'circulation samples clear')
    sheet = Image.new('RGB', (1800, 2520), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [1,.52,.44], [0,9,25], 165, None),
        ('crown', [.48,.23,-1], [0,14,z], 122, None),
        ('interior', [.35,.48,-1], [0,-8,z], 33, (2,z-4)),
        ('section', [-1,.07,0], [0,14,63], 122, (0,.04)),
        ('coffers', [0,.34,-1], [0,-15,z+17], 12, (2,z+14)),
        ('crossing', [1,.28,.24], [0,0,46], 38, None),
        ('coil', [.1,1,-.32], [0,-5,z], 42, None),
        ('plan', [.01,1,-.04], [0,-18,z], 72, None),
    ]):
        mid = tri.mean(1)
        keep = slice(None) if i==0 else mid[:,2]>32
        if i in (1,2,4,6,7):
            keep &= mid[:,2]>=49
        if i==4:
            keep &= mid[:,1]<-11.2
        if i==5:
            keep &= (mid[:,2]>33.9)&(mid[:,2]<59)&(abs(mid[:,0])<2.6)&(mid[:,1]<6.3)&(mid[:,1]>-5)
        if i==6:
            keep &= (mid[:,1]<1.8)&(np.hypot(mid[:,0],mid[:,2]-z)<11.3)
        if i==7:
            keep &= mid[:,1]<-12
        im = view(tri[keep], rgb[keep], eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'chasse-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'GOTHIC CATHEDRAL   /   LA CHASSE    /    {name.upper()}', font_size=17)
    sheet.save(OUT / "chasse.png")
    sheet.thumbnail((840,1176))
    sheet.save(OUT / "chasse-preview.png")


if __name__ == '__main__':
    main()
